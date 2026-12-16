"""Shared sampling helpers for Mesh2SDF datasets."""

import hashlib
import io
import os
from pathlib import Path
import zipfile

import cv2
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset
from torch.utils.data._utils.collate import default_collate


class SDFDatasetMixin(Dataset):
    """Base for Mesh2SDF datasets and their shared sampling behavior."""

    CUBEMAP_SUBSEQ_IDS = tuple(range(6))
    GT_LATENT_FILENAME_SUFFIX = ""
    AVAILABLE_MODALITIES = frozenset({
        "images", "cameras", "surface", "geo_points", "conditioning_latent",
        "visible_geometry_latent", "image_features", "cubemap_images", "gt_latent",
    })

    def __init__(self, common_conf):
        super().__init__()
        self.img_size = common_conf.img_size
        self.patch_size = common_conf.patch_size
        self.aug_scale = common_conf.aug_scale
        self.rescale = common_conf.rescale
        self.rescale_aug = common_conf.rescale_aug
        self.landscape_check = common_conf.landscape_check
        self.allow_duplicate_img = common_conf.allow_duplicate_img
        self.pc_size = common_conf.pc_size
        self.pc_sharpedge_size = common_conf.pc_sharpedge_size
        self.pointcloud_sample = getattr(common_conf, "pointcloud_sample", True)
        self.return_normal = common_conf.return_normal
        self.return_color = bool(getattr(common_conf, "return_color", False))
        self.sharpedge_label = common_conf.sharpedge_label
        self.sdf_size = common_conf.sdf_size
        self.sdf_surface_size = int(getattr(common_conf, "sdf_surface_size", 0))
        self.sdf_near_size = common_conf.sdf_near_size
        self.sdf_sharpedge_size = common_conf.sdf_sharpedge_size
        self.sdf_label = common_conf.sdf_label
        self.configure_geometry_coordinate_frame(
            getattr(common_conf, "geometry_coordinate_frame", "hunyuan")
        )
        self.load_visible_geometry_latent = False
        self.visible_geometry_latent_root = None
        self.load_cubemap_images = False
        self.cubemap_image_root = None
        self._cubemap_zip_pid = None
        self._cubemap_zip_file = None
        self.cubemap_fov = 90.0
        self.cubemap_resolution = 518
        self.cubemap_include_cls_token = True
        self.cubemap_patch_size = 14
        if self.sdf_surface_size < 0:
            raise ValueError("sdf_surface_size must be non-negative")

    def configure_geometry_coordinate_frame(self, coordinate_frame):
        if coordinate_frame not in ("opencv", "hunyuan"):
            raise ValueError("geometry_coordinate_frame must be 'opencv' or 'hunyuan'")
        self.geometry_coordinate_frame = coordinate_frame

    def geometry_input_transform(self, transform):
        """Convert a world-to-OpenCV transform to the selected geometry axes."""
        if self.geometry_coordinate_frame == "hunyuan":
            conversion = transform.new_tensor([1.0, -1.0, -1.0, 1.0])
            return conversion[:, None] * transform
        return transform

    def configure_modalities(
        self,
        modalities,
        *,
        dataset_label,
        default_modalities=("images", "cameras", "surface", "geo_points"),
        load_conditioning_latent=False,
        conditioning_latent_root=None,
        load_visible_geometry_latent=False,
        visible_geometry_latent_root=None,
        image_feature_root=None,
        cubemap_image_root=None,
        cubemap_fov=90.0,
        cubemap_resolution=518,
        cubemap_include_cls_token=True,
        gt_latent_root=None,
        gt_latent_source="latent",
    ):
        if modalities is None:
            resolved = set(default_modalities)
            if load_conditioning_latent:
                resolved.add("conditioning_latent")
            if load_visible_geometry_latent:
                resolved.add("visible_geometry_latent")
            if image_feature_root is not None:
                resolved.add("image_features")
        else:
            resolved = {str(modality) for modality in modalities}
            unknown = resolved - self.AVAILABLE_MODALITIES
            if unknown:
                raise ValueError(
                    f"Unknown {dataset_label} modalities: {sorted(unknown)}. "
                    f"Available: {sorted(self.AVAILABLE_MODALITIES)}"
                )
        if gt_latent_root is not None:
            resolved.add("gt_latent")
        if "gt_latent" in resolved and gt_latent_root is None:
            raise ValueError("gt_latent_root is required for the gt_latent modality")
        self.modalities = resolved
        self.configure_gt_latents(gt_latent_root, gt_latent_source)
        self.configure_conditioning_latents(
            "conditioning_latent" in self.modalities, conditioning_latent_root
        )
        self.configure_visible_geometry_latents(
            "visible_geometry_latent" in self.modalities, visible_geometry_latent_root
        )
        self.configure_cubemap_images(
            "cubemap_images" in self.modalities,
            cubemap_image_root,
            fov=cubemap_fov,
            resolution=cubemap_resolution,
            include_cls_token=cubemap_include_cls_token,
        )
        self.image_feature_root = Path(image_feature_root) if image_feature_root is not None else None
        if "image_features" in self.modalities and (
            self.image_feature_root is None or not self.image_feature_root.is_dir()
        ):
            raise ValueError(f"Image feature root does not exist: {self.image_feature_root}")

    def configure_cubemap_images(
        self,
        enabled,
        root,
        *,
        fov=90.0,
        resolution=518,
        include_cls_token=True,
        patch_size=14,
    ):
        self.load_cubemap_images = bool(enabled)
        self.cubemap_image_root = Path(root) if root is not None else None
        self.cubemap_fov = float(fov)
        self.cubemap_resolution = int(resolution)
        self.cubemap_include_cls_token = bool(include_cls_token)
        self.cubemap_patch_size = int(patch_size)
        if self.cubemap_resolution < self.cubemap_patch_size or (
            self.cubemap_resolution % self.cubemap_patch_size != 0
        ):
            raise ValueError(
                f"cubemap_resolution={self.cubemap_resolution} must be a positive "
                f"multiple of cubemap_patch_size={self.cubemap_patch_size}"
            )
        if not np.isfinite(self.cubemap_fov) or not (0.0 < self.cubemap_fov < 180.0):
            raise ValueError(f"Invalid cubemap_fov={self.cubemap_fov!r}")
        if self.load_cubemap_images:
            if self.cubemap_image_root is None:
                raise ValueError(
                    "cubemap_image_root is required when modalities contains cubemap_images"
                )
            is_zip = (
                self.cubemap_image_root.is_file()
                and self.cubemap_image_root.suffix.lower() == ".zip"
            )
            if not self.cubemap_image_root.is_dir() and not is_zip:
                raise ValueError(
                    f"Cubemap image root does not exist: {self.cubemap_image_root}"
                )
            self._cubemap_zip_is_archive = is_zip
        else:
            self._cubemap_zip_is_archive = False

    def _get_cubemap_zip(self):
        pid = os.getpid()
        if self._cubemap_zip_file is None or self._cubemap_zip_pid != pid:
            self._cubemap_zip_file = zipfile.ZipFile(self.cubemap_image_root, "r")
            self._cubemap_zip_pid = pid
        return self._cubemap_zip_file

    def _load_cubemap_dino_images(self, cube_dir, subseq_ids, *, mask_dir=None):
        """Load uint8 RGB cubemap faces ordered by ``subseq_ids`` for on-the-fly DINOv2."""
        cube_dir = Path(cube_dir)
        selected_faces = tuple(
            int(face) for face in (self.CUBEMAP_SUBSEQ_IDS if subseq_ids is None else subseq_ids)
        )
        zf = self._get_cubemap_zip() if getattr(self, "_cubemap_zip_is_archive", False) else None
        cube_rel = cube_dir.relative_to(self.cubemap_image_root).as_posix() if zf is not None else None
        mask_rel = (
            Path(mask_dir).relative_to(self.cubemap_image_root).as_posix()
            if (zf is not None and mask_dir is not None)
            else None
        )
        faces = None
        for slot, face_id in enumerate(selected_faces):
            if zf is not None:
                face_member = f"{cube_rel}/{face_id:04d}.jpg"
                try:
                    raw_face = zf.read(face_member)
                except KeyError as exc:
                    raise FileNotFoundError(
                        f"Missing cubemap face image in {self.cubemap_image_root}: {face_member}"
                    ) from exc
                with Image.open(io.BytesIO(raw_face)) as image:
                    rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
            else:
                face_path = cube_dir / f"{face_id:04d}.jpg"
                if not face_path.is_file():
                    raise FileNotFoundError(f"Missing cubemap face image: {face_path}")
                with Image.open(face_path) as image:
                    rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
            h, w = rgb.shape[:2]
            if faces is None:
                faces = np.empty((len(selected_faces), h, w, 3), dtype=np.uint8)
            if mask_dir is not None:
                if zf is not None:
                    mask_member = f"{mask_rel}/{face_id:04d}.png"
                    try:
                        raw_mask = zf.read(mask_member)
                    except KeyError as exc:
                        raise FileNotFoundError(
                            f"Missing cubemap anonymization mask in {self.cubemap_image_root}: {mask_member}"
                        ) from exc
                    with Image.open(io.BytesIO(raw_mask)) as mask_image:
                        mask = np.asarray(mask_image.convert("L"))
                    mask_label = mask_member
                else:
                    mask_path = Path(mask_dir) / f"{face_id:04d}.png"
                    if not mask_path.is_file():
                        raise FileNotFoundError(f"Missing cubemap anonymization mask: {mask_path}")
                    with Image.open(mask_path) as mask_image:
                        mask = np.asarray(mask_image.convert("L"))
                    mask_label = mask_path
                if mask.shape != (h, w):
                    raise ValueError(f"Mask {mask_label} shape {mask.shape} != {(h, w)}")
                invalid = mask == 0
                if invalid.any():
                    rgb = rgb.copy()
                    rgb[invalid] = 0
            faces[slot] = rgb

        tensor = torch.from_numpy(faces).permute(0, 3, 1, 2).contiguous()
        grid_side = self.cubemap_resolution // self.cubemap_patch_size
        return {
            "cubemap_images": tensor,
            "image_feature_grid_size": torch.tensor([grid_side, grid_side], dtype=torch.long),
            "image_feature_patch_size": torch.tensor(self.cubemap_patch_size, dtype=torch.long),
            "image_features_include_cls": torch.tensor(
                self.cubemap_include_cls_token, dtype=torch.bool
            ),
            "image_feature_backbone": torch.tensor(2, dtype=torch.uint8),
            "image_feature_projection": torch.tensor(1, dtype=torch.uint8),
            "image_feature_face_indices": torch.tensor(selected_faces, dtype=torch.long),
            "image_feature_fov": torch.tensor(self.cubemap_fov, dtype=torch.float32),
        }

    def configure_conditioning_latents(self, enabled, root):
        self.load_conditioning_latent = bool(enabled)
        self.conditioning_latent_root = Path(root) if root is not None else None
        if self.load_conditioning_latent:
            if self.conditioning_latent_root is None:
                raise ValueError(
                    "conditioning_latent_root is required when load_conditioning_latent=True"
                )
            if not self.conditioning_latent_root.is_dir():
                raise ValueError(
                    f"Conditioning latent root does not exist: {self.conditioning_latent_root}"
                )

    def configure_visible_geometry_latents(self, enabled, root):
        """Configure latents encoding the geometry visible in the input views."""
        self.load_visible_geometry_latent = bool(enabled)
        self.visible_geometry_latent_root = Path(root) if root is not None else None
        if self.load_visible_geometry_latent:
            if self.visible_geometry_latent_root is None:
                raise ValueError(
                    "visible_geometry_latent_root is required when "
                    "load_visible_geometry_latent=True"
                )
            if not self.visible_geometry_latent_root.is_dir():
                raise ValueError(
                    "Visible geometry latent root does not exist: "
                    f"{self.visible_geometry_latent_root}"
                )

    def configure_gt_latents(self, root, source="latent"):
        """Configure panorama-specific precomputed VAE targets.

        Files are expected at
        ``<root>/<scene>/<frame><GT_LATENT_FILENAME_SUFFIX>.pt`` and must
        contain a ``latent`` tensor shaped ``[1, N, C]`` (or directly
        ``[N, C]``). With ``source='posterior'``, files are read from
        ``<frame>_before_sampling.pt`` and must contain ``posterior_mean`` and
        ``posterior_logvar`` so the model can sample a fresh target on-device.
        """
        self.gt_latent_root = Path(root) if root is not None else None
        self.load_gt_latent = self.gt_latent_root is not None
        self.gt_latent_source = str(source).lower()
        if self.gt_latent_source not in {"latent", "posterior"}:
            raise ValueError(
                "gt_latent_source must be 'latent' or 'posterior', got "
                f"{source!r}"
            )
        if self.load_gt_latent:
            if not self.gt_latent_root.is_dir():
                raise ValueError(
                    f"GT latent root does not exist: {self.gt_latent_root}"
                )

    def _pointcloud_rng(self, seq_name, sample_id, first_subseq_id):
        key = (type(self).__name__, self.split, seq_name, sample_id, int(first_subseq_id))
        if self.split == "train" and self.pointcloud_sample:
            return np.random.default_rng()
        return self.deterministic_rng(*key)

    def resize_image(self, image, interpolation=cv2.INTER_LANCZOS4):
        return cv2.resize(
            image, (self.img_size, self.img_size), interpolation=interpolation
        )

    @staticmethod
    def _image_to_tensor(image):
        image = np.ascontiguousarray(image)
        return torch.from_numpy(image).permute(2, 0, 1).float().div_(255.0)

    @staticmethod
    def _intrinsics_to_resized_pixels(intrinsics, orig_size_hw, new_size_hw):
        intrinsics = intrinsics.copy()
        if all(
            abs(intrinsics[row, col]) <= 2.0
            for row, col in ((0, 0), (1, 1), (0, 2), (1, 2))
        ):
            intrinsics[0, :] *= float(orig_size_hw[1])
            intrinsics[1, :] *= float(orig_size_hw[0])
        intrinsics[0, :] *= new_size_hw[1] / float(orig_size_hw[1])
        intrinsics[1, :] *= new_size_hw[0] / float(orig_size_hw[0])
        return intrinsics

    @staticmethod
    def _has_complete_cube_faces(path):
        return all((path / f"{face_idx:04d}.jpg").is_file() for face_idx in range(6))

    @staticmethod
    def _validate_single_latent(tensor, path, description):
        """Validate a saved single-sample latent and remove its batch axis."""
        if not torch.is_tensor(tensor):
            raise ValueError(f"No {description} tensor found in {path}")
        if tensor.ndim == 3:
            if tensor.shape[0] != 1:
                raise ValueError(
                    f"Expected one {description} in {path}, got {tuple(tensor.shape)}"
                )
            tensor = tensor[0]
        if tensor.ndim != 2:
            raise ValueError(
                f"Expected {description} [N, C] or [1, N, C] in {path}, "
                f"got {tuple(tensor.shape)}"
            )
        if not torch.isfinite(tensor).all():
            raise ValueError(
                f"{description.capitalize()} contains non-finite values: {path}"
            )
        return tensor.float()

    @classmethod
    def _load_panorama_image_features(cls, checkpoint, path, *, subseq_ids=None):
        """Validate equirectangular or cubemap DINO features and retain layout metadata."""
        if not isinstance(checkpoint, dict):
            raise ValueError(f"Panorama feature file must include grid metadata: {path}")
        projection = checkpoint.get("projection")
        if projection not in {"equirectangular", "cubemap"}:
            raise ValueError(
                f"Expected equirectangular or cubemap panorama features in {path}, "
                f"got projection={projection!r}"
            )

        grid_size = checkpoint.get("grid_size")
        if not isinstance(grid_size, (list, tuple)) or len(grid_size) != 2:
            raise ValueError(f"Missing two-dimensional grid_size metadata in {path}")
        grid_size = tuple(int(value) for value in grid_size)
        if min(grid_size) < 1:
            raise ValueError(f"Invalid panorama grid_size {grid_size} in {path}")

        includes_cls = bool(checkpoint.get("includes_cls_token", False))
        expected_tokens_per_grid = grid_size[0] * grid_size[1] + int(includes_cls)

        model_name = str(checkpoint.get("model", "")).lower()
        if "dinov3" in model_name:
            backbone = 3
        elif "dinov2" in model_name:
            backbone = 2
        else:
            raise ValueError(f"Cannot identify DINO backbone from model metadata in {path}")

        raw_patch_size = checkpoint.get("patch_size")
        if raw_patch_size is None:
            patch_size = 14 if backbone == 2 else 16
        else:
            patch_size = int(raw_patch_size)
            if patch_size < 1:
                raise ValueError(f"Invalid patch_size {raw_patch_size!r} in {path}")

        if projection == "equirectangular":
            features = cls._validate_single_latent(
                checkpoint.get("patch_features"), path, "panorama patch features"
            )
            if features.shape[0] != expected_tokens_per_grid:
                raise ValueError(
                    f"Panorama feature/token metadata mismatch in {path}: got "
                    f"{features.shape[0]} tokens, expected {expected_tokens_per_grid} from "
                    f"grid_size={grid_size}, includes_cls_token={includes_cls}"
                )
            return {
                "image_features": features,
                "image_feature_grid_size": torch.tensor(grid_size, dtype=torch.long),
                "image_feature_patch_size": torch.tensor(patch_size, dtype=torch.long),
                "image_features_include_cls": torch.tensor(includes_cls, dtype=torch.bool),
                "image_feature_backbone": torch.tensor(backbone, dtype=torch.uint8),
                "image_feature_projection": torch.tensor(0, dtype=torch.uint8),
            }

        raw_features = checkpoint.get("patch_features")
        if not torch.is_tensor(raw_features):
            raise ValueError(f"No cubemap patch features tensor found in {path}")
        if raw_features.ndim != 3:
            raise ValueError(
                f"Expected cubemap patch features [F, N, C] in {path}, "
                f"got {tuple(raw_features.shape)}"
            )
        if not torch.isfinite(raw_features).all():
            raise ValueError(f"Cubemap patch features contain non-finite values: {path}")
        num_faces, tokens_per_face, embed_dim = raw_features.shape
        if tokens_per_face != expected_tokens_per_grid:
            raise ValueError(
                f"Cubemap feature/token metadata mismatch in {path}: got "
                f"{tokens_per_face} tokens/face, expected {expected_tokens_per_grid} from "
                f"grid_size={grid_size}, includes_cls_token={includes_cls}"
            )

        stored_faces = checkpoint.get("face_indices")
        if stored_faces is None:
            stored_faces = tuple(range(num_faces))
        else:
            stored_faces = tuple(int(value) for value in stored_faces)
            if len(stored_faces) != num_faces or len(set(stored_faces)) != num_faces:
                raise ValueError(
                    f"Invalid face_indices {stored_faces!r} for {num_faces} faces in {path}"
                )
        face_to_slot = {face_id: slot for slot, face_id in enumerate(stored_faces)}

        if subseq_ids is None:
            selected_faces = stored_faces
        else:
            selected_faces = tuple(int(value) for value in subseq_ids)
            if not selected_faces:
                raise ValueError("subseq_ids cannot be empty for cubemap features")
            missing_faces = [face for face in selected_faces if face not in face_to_slot]
            if missing_faces:
                raise ValueError(
                    f"Requested cubemap faces {missing_faces} not present in {path} "
                    f"(available: {stored_faces})"
                )

        slot_indices = [face_to_slot[face_id] for face_id in selected_faces]
        features = raw_features[slot_indices].reshape(-1, embed_dim).float().contiguous()
        fov = float(checkpoint.get("fov", 90.0))
        if not np.isfinite(fov) or not (0.0 < fov < 180.0):
            raise ValueError(f"Invalid cubemap fov {fov!r} in {path}")

        return {
            "image_features": features,
            "image_feature_grid_size": torch.tensor(grid_size, dtype=torch.long),
            "image_feature_patch_size": torch.tensor(patch_size, dtype=torch.long),
            "image_features_include_cls": torch.tensor(includes_cls, dtype=torch.bool),
            "image_feature_backbone": torch.tensor(backbone, dtype=torch.uint8),
            "image_feature_projection": torch.tensor(1, dtype=torch.uint8),
            "image_feature_face_indices": torch.tensor(selected_faces, dtype=torch.long),
            "image_feature_fov": torch.tensor(fov, dtype=torch.float32),
        }

    @staticmethod
    def _require_single_panorama(ids, description):
        if len(ids) != 1:
            raise ValueError(
                f"Precomputed {description} require exactly one panorama per sample"
            )
        return f"{int(ids[0]):05d}"

    def _load_conditioning_latent(self, seq_name, ids):
        frame_id = self._require_single_panorama(ids, "conditioning latents")
        latent_path = self.conditioning_latent_root / seq_name / f"{frame_id}.pt"
        checkpoint = torch.load(latent_path, map_location="cpu", weights_only=True)
        latent = checkpoint.get("latent") if isinstance(checkpoint, dict) else checkpoint
        return self._validate_single_latent(
            latent,
            latent_path,
            "conditioning latent",
        )

    def _load_visible_geometry_latent(self, seq_name, ids):
        frame_id = self._require_single_panorama(ids, "visible geometry latents")
        latent_path = self.visible_geometry_latent_root / seq_name / f"{frame_id}.pt"
        if not latent_path.is_file():
            raise FileNotFoundError(f"Missing visible geometry latent: {latent_path}")
        checkpoint = torch.load(latent_path, map_location="cpu", weights_only=True)
        latent = checkpoint.get("latent") if isinstance(checkpoint, dict) else checkpoint
        return self._validate_single_latent(
            latent,
            latent_path,
            "visible geometry latent",
        )

    def _load_gt_latent(self, seq_name, ids, *, latent_root=None):
        frame_id = self._require_single_panorama(ids, "GT latents")
        filename_suffix = self.GT_LATENT_FILENAME_SUFFIX
        if self.gt_latent_source == "posterior":
            filename_suffix += "_before_sampling"
        root = Path(latent_root) if latent_root is not None else self.gt_latent_root
        latent_path = root / seq_name / f"{frame_id}{filename_suffix}.pt"
        if not latent_path.is_file():
            raise FileNotFoundError(f"Missing GT latent: {latent_path}")
        checkpoint = torch.load(latent_path, map_location="cpu", weights_only=True)
        if self.gt_latent_source == "posterior":
            if not isinstance(checkpoint, dict):
                raise ValueError(f"Expected posterior dictionary in {latent_path}")
            return {
                "gt_latent_posterior_mean": self._validate_single_latent(
                    checkpoint.get("posterior_mean"),
                    latent_path,
                    "posterior_mean",
                ),
                "gt_latent_posterior_logvar": self._validate_single_latent(
                    checkpoint.get("posterior_logvar"),
                    latent_path,
                    "posterior_logvar",
                ),
            }

        latent = checkpoint.get("latent") if isinstance(checkpoint, dict) else checkpoint
        return self._validate_single_latent(latent, latent_path, "GT latent")

    def _normalize_extrinsics(self, extrinsics, translation_scale=None):
        if extrinsics is None:
            return None
        normalized = extrinsics @ torch.linalg.inv(extrinsics[:, :1])
        if translation_scale is None:
            translations = torch.linalg.inv(normalized)[..., :3, 3]
            translation_scale = translations.norm(dim=-1).median().clamp(min=1e-1)
        else:
            translation_scale = torch.as_tensor(
                translation_scale,
                dtype=normalized.dtype,
                device=normalized.device,
            ).clamp(min=1e-6)
        normalized[..., :3, 3] /= translation_scale
        if self.geometry_coordinate_frame == "hunyuan":
            normalized = normalized * normalized.new_tensor([1.0, -1.0, -1.0, 1.0])
        return normalized

    @staticmethod
    def dynamic_pad_collate_fn(batch):
        return default_collate(batch)

    @classmethod
    def _validate_subseq_ids(cls, subseq_ids):
        """Normalize and validate a cubemap face selection."""
        if subseq_ids is None:
            return None

        normalized = tuple(int(subseq_id) for subseq_id in subseq_ids)
        if not normalized:
            raise ValueError("subseq_ids cannot be empty")

        valid_ids = set(cls.CUBEMAP_SUBSEQ_IDS)
        if any(subseq_id not in valid_ids for subseq_id in normalized):
            first_id = cls.CUBEMAP_SUBSEQ_IDS[0]
            last_id = cls.CUBEMAP_SUBSEQ_IDS[-1]
            raise ValueError(
                "subseq_ids must contain cubemap face ids in "
                f"[{first_id}, {last_id}]"
            )
        return normalized

    def configure_subseq_ids(self, subseq_ids=None):
        """Validate and store an optional fixed cubemap face selection."""
        self.subseq_ids = self._validate_subseq_ids(subseq_ids)

    def select_subseq_ids(self, subseq_ids=None):
        """Return the configured/overridden faces, or select the default faces."""
        selected = self._validate_subseq_ids(subseq_ids)
        if selected is None:
            selected = self.subseq_ids
        if selected is not None:
            return np.asarray(selected, dtype=np.int64)

        selected = np.asarray(self.CUBEMAP_SUBSEQ_IDS, dtype=np.int64)
        if self.split == "train":
            selected = np.random.choice(
                selected,
                len(selected),
                replace=self.allow_duplicate_img,
            )
        return selected

    @staticmethod
    def deterministic_rng(*key_parts):
        """Create a process-independent RNG for repeatable validation samples."""
        key = "\x1f".join(str(part) for part in key_parts).encode("utf-8")
        seed = int.from_bytes(hashlib.sha256(key).digest()[:8], "little")
        return np.random.default_rng(seed)

    def load_surface_points(
        self,
        rng,
        random_surface,
        sharpedge_surface,
        random_surface_rgb=None,
        sharpedge_surface_rgb=None,
    ):
        sample_groups = []
        for points, colors, sample_count, label in (
            (random_surface, random_surface_rgb, self.pc_size, 0),
            (sharpedge_surface, sharpedge_surface_rgb, self.pc_sharpedge_size, 1),
        ):
            if sample_count <= 0:
                continue

            indices = rng.choice(points.shape[0], sample_count, replace=False)
            samples = points[indices]
            if self.return_color:
                if colors is None:
                    raise ValueError(
                        "return_color=true requires RGB arrays in the surface NPZ"
                    )
                if len(colors) != len(points):
                    raise ValueError(
                        f"Surface RGB/point count mismatch: {len(colors)} colors "
                        f"for {len(points)} points."
                    )
                samples = np.concatenate(
                    (samples, colors[indices].astype(np.float32) / 255.0), axis=1
                )
            if self.sharpedge_label:
                labels = np.full((sample_count, 1), label)
                samples = np.concatenate((samples, labels), axis=1)
            sample_groups.append(samples)

        if not sample_groups:
            raise ValueError("At least one surface sample count must be positive.")

        surface_normal = torch.from_numpy(np.concatenate(sample_groups, axis=0)).float()
        surface = surface_normal[:, :3]
        if self.return_normal:
            normals = torch.nn.functional.normalize(surface_normal[:, 3:6], p=2, dim=1)
            surface = torch.cat((surface, normals), dim=-1)
        if self.sharpedge_label:
            surface = torch.cat((surface, surface_normal[:, -1:]), dim=-1)
        if self.return_color:
            # Keep the legacy normal/edge-label feature prefix intact so old
            # encoder weights can be expanded with zero-initialized RGB columns.
            surface = torch.cat((surface, surface_normal[:, 6:9]), dim=-1)
        return surface

    def surface_rgb_kwargs(self, data):
        if not self.return_color:
            return {}
        color_keys = (
            ("random_surface_rgb", "sharp_surface_rgb")
            if self.pc_sharpedge_size > 0
            else ("random_surface_rgb",)
        )
        present = [key in data.files for key in color_keys]
        if any(present) and not all(present):
            missing = [key for key, exists in zip(color_keys, present) if not exists]
            raise ValueError(
                f"Incomplete surface RGB data; missing: {', '.join(missing)}"
            )
        if not all(present):
            return {}
        result = {"random_surface_rgb": data["random_surface_rgb"]}
        if self.pc_sharpedge_size > 0:
            result["sharpedge_surface_rgb"] = data["sharp_surface_rgb"]
        return result

    @staticmethod
    def load_sampling_bounds(data):
        """Load the full padded UDF sampling domain, never the mesh enclosure."""
        if "sampling_bounds_corners" in data:
            corners = np.asarray(data["sampling_bounds_corners"], dtype=np.float32)
            if corners.shape != (8, 3) or not np.isfinite(corners).all():
                raise ValueError("Sampling bounds corners must be finite with shape (8, 3)")
            edges = corners[[4, 2, 1]] - corners[0]
            lengths = np.linalg.norm(edges, axis=-1)
            if np.any(lengths <= 0):
                raise ValueError("Sampling bounds edges must have positive lengths")
            axes = edges / lengths[:, None]
            bits = np.array([[x, y, z] for x in (0, 1)
                             for y in (0, 1) for z in (0, 1)])
            if (not np.allclose(axes @ axes.T, np.eye(3), atol=1e-4)
                    or not np.allclose(corners, corners[0] + bits @ edges, atol=1e-4)):
                raise ValueError("Sampling bounds corners must form an ordered orthogonal box")
            return torch.from_numpy(corners.copy())
        key = "bounds"
        if key not in data:
            return torch.full((8, 3), float("nan"))
        bounds = np.asarray(data[key], dtype=np.float32).reshape(2, 3)
        if not np.isfinite(bounds).all() or np.any(bounds[1] <= bounds[0]):
            raise ValueError("Geometry bounds must be finite with positive extents")
        corners = np.array([
            [bounds[i, 0], bounds[j, 1], bounds[k, 2]]
            for i in range(2) for j in range(2) for k in range(2)
        ], dtype=np.float32)
        return torch.from_numpy(corners)

    def load_sdf_points(
        self,
        rng,
        vol_points,
        vol_label,
        near_points,
        near_label,
        sharpedge_points,
        sharpedge_label,
        vol_rgb=None,
        vol_rgb_valid=None,
        near_rgb=None,
        sharpedge_rgb=None,
    ):
        sample_groups = []
        has_rgb = any(
            colors is not None for colors in (vol_rgb, near_rgb, sharpedge_rgb)
        )
        if has_rgb and not all(
            colors is not None for colors in (vol_rgb, near_rgb, sharpedge_rgb)
        ):
            raise ValueError("UDF RGB arrays must contain vol, random-near, and sharp-near colors.")

        for points, distances, colors, color_valid, sample_count, label in (
            (vol_points, vol_label, vol_rgb, vol_rgb_valid, self.sdf_size, 0),
            (near_points, near_label, near_rgb, None, self.sdf_near_size, 1),
            (
                sharpedge_points,
                sharpedge_label,
                sharpedge_rgb,
                None,
                self.sdf_sharpedge_size,
                2,
            ),
        ):
            if sample_count <= 0:
                continue

            indices = rng.choice(points.shape[0], sample_count, replace=False)
            samples = np.concatenate((points[indices], distances[indices, None]), axis=1)
            if has_rgb:
                if len(colors) != len(points):
                    raise ValueError(
                        f"RGB/point count mismatch: {len(colors)} colors for {len(points)} points."
                    )
                sampled_rgb = colors[indices].astype(np.float32) / 255.0
                if color_valid is None:
                    sampled_valid = np.ones((sample_count, 1), dtype=np.float32)
                else:
                    if len(color_valid) != len(points):
                        raise ValueError(
                            "RGB validity/point count mismatch: "
                            f"{len(color_valid)} flags for {len(points)} points."
                        )
                    sampled_valid = color_valid[indices, None].astype(np.float32)
                # Layout with color: XYZ, distance, RGB in [0, 1], RGB-valid.
                samples = np.concatenate(
                    (samples, sampled_rgb, sampled_valid), axis=1
                )
            if self.sdf_label:
                labels = np.full((sample_count, 1), label)
                samples = np.concatenate((samples, labels), axis=1)
            sample_groups.append(samples)

        if not sample_groups:
            raise ValueError("At least one SDF sample count must be positive.")

        return torch.from_numpy(np.concatenate(sample_groups, axis=0)).float()

    def add_exact_surface_points(self, rng, surface, geo_points):
        """Append configurable, exactly-on-surface UDF/RGB supervision."""
        if self.sdf_surface_size == 0:
            return geo_points
        if surface is None or geo_points is None:
            raise ValueError(
                "sdf_surface_size > 0 requires both surface and geo_points modalities"
            )
        if not self.return_color:
            raise ValueError("sdf_surface_size > 0 requires return_color=true")
        if self.sdf_surface_size > len(surface):
            raise ValueError(
                f"sdf_surface_size={self.sdf_surface_size} exceeds the "
                f"{len(surface)} loaded surface points"
            )

        indices = torch.from_numpy(
            rng.choice(len(surface), self.sdf_surface_size, replace=False)
        ).long()
        selected = surface[indices]
        exact = torch.cat(
            (
                selected[:, :3],
                selected.new_zeros((len(selected), 1)),
                selected[:, -3:],
                selected.new_ones((len(selected), 1)),
            ),
            dim=1,
        )
        if self.sdf_label:
            exact = torch.cat(
                (exact, exact.new_full((len(exact), 1), 3.0)),
                dim=1,
            )
        if exact.shape[1] != geo_points.shape[1]:
            raise ValueError(
                "Exact-surface and UDF point layouts do not match: "
                f"{exact.shape[1]} vs {geo_points.shape[1]} columns"
            )
        return torch.cat((geo_points, exact), dim=0)

    def sdf_rgb_kwargs(self, data):
        """Extract optional RGB arrays from a UDF NPZ without requiring them."""
        if not self.return_color:
            return {}
        color_keys = ("vol_rgb", "random_near_rgb", "sharp_near_rgb")
        present = [key in data.files for key in color_keys]
        if any(present) and not all(present):
            missing = [key for key, exists in zip(color_keys, present) if not exists]
            raise ValueError(f"Incomplete UDF RGB data; missing: {', '.join(missing)}")
        if not all(present):
            return {}
        return {
            "vol_rgb": data["vol_rgb"],
            "vol_rgb_valid": (
                data["vol_rgb_valid"] if "vol_rgb_valid" in data.files else None
            ),
            "near_rgb": data["random_near_rgb"],
            "sharpedge_rgb": data["sharp_near_rgb"],
        }
