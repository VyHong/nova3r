"""Persistent official WT-DiT r69l inference; stdout is a JSON-only protocol."""
import argparse
from contextlib import redirect_stdout
import copy
import json
from pathlib import Path
import sys
import traceback

import numpy as np
from PIL import Image


def prepare_rgba(image, input_projection, image_size):
    """Keep perspective inputs unchanged and letterbox ERP without warping it."""
    rgb = image.convert('RGB')
    if input_projection == 'cubemap':
        if rgb.width != rgb.height:
            raise ValueError('World Tracing native cubemap inputs must be square')
        return np.asarray(rgb.convert('RGBA')), slice(None)
    if rgb.width != 2 * rgb.height:
        raise ValueError('World Tracing ERP input must be exactly 2:1')
    height = image_size // 2
    top = (image_size - height) // 2
    content = slice(top, top + height)
    rgba = np.zeros((image_size, image_size, 4), dtype=np.uint8)
    rgba[content] = np.asarray(rgb.resize((image_size, height), Image.Resampling.BILINEAR).convert('RGBA'))
    return rgba, content


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--repo', required=True, type=Path)
    parser.add_argument('--device', required=True)
    parser.add_argument('--settings', required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[3]
    sys.path[:0] = [str(root/'deps/worldtracing-runtime'), str(args.repo.resolve())]
    settings = json.loads(args.settings)
    input_projection = settings.get('input_projection', 'cubemap')
    protocol = sys.stdout
    try:
        with redirect_stdout(sys.stderr):
            import torch
            from wt.checkpoint import build_model_and_load_ckpt, resolve_ckpt_path
            from wt.data import preprocess_rgba_for_model
            from wt.inference import inference_diffusion, _bypass_activation_checkpointing
            torch.set_num_threads(4)
            device = torch.device(args.device)
            checkpoint = resolve_ckpt_path(settings['checkpoint'])
            model, cfg = build_model_and_load_ckpt(settings['config'], checkpoint, device)
            cfg = copy.deepcopy(cfg)
            cfg['inference_kwargs']['num_steps'] = settings['steps']
            if cfg['image_size'] != 840 or model.num_layers != 6:
                raise ValueError('The released r69l scene protocol requires 840 pixels and six layers')
        print(json.dumps(dict(ready=True, checkpoint=str(checkpoint), image_size=840,
                              layers=6, input_projection=input_projection,
                              mask_source='opaque RGB content, never GT geometry')),
              file=protocol, flush=True)
    except Exception as exc:
        traceback.print_exc(file=sys.stderr)
        print(json.dumps({'error': str(exc)}), file=protocol, flush=True)
        return
    for line in sys.stdin:
        try:
            request = json.loads(line)
            outputs = []
            with redirect_stdout(sys.stderr):
                for index, path in enumerate(request['paths']):
                    with Image.open(path) as image:
                        rgba, content = prepare_rgba(image, input_projection, cfg['image_size'])
                    # The alpha mask denotes RGB content. ERP padding is outside it.
                    rgb_t, input_mask, intrinsics = preprocess_rgba_for_model(
                        rgba, image_size=840, num_layers=6, alpha_erode_px=0,
                        center_crop=False, bg_color=None)
                    torch.manual_seed(request['seed'] + index)
                    if device.type == 'cuda':
                        torch.cuda.manual_seed(request['seed'] + index)
                    print(f'[worldtracing] image {index+1}/{len(request["paths"])}: {path}', flush=True)
                    with torch.no_grad(), torch.autocast(device_type=device.type,
                            dtype=torch.bfloat16, enabled=device.type=='cuda'), \
                            _bypass_activation_checkpointing(model):
                        xyz, mask, _ = inference_diffusion(
                            model, rgb_t.to(device), gt_mask=input_mask.to(device),
                            use_gt_mask=True, intrinsics=intrinsics.to(device),
                            invalid_fill_mode='noise', **cfg['inference_kwargs'])
                    points = xyz[0].float().cpu().numpy()
                    points[~mask[0].cpu().numpy().astype(bool)] = np.nan
                    if points.shape != (6, 840, 840, 3):
                        raise ValueError(f'Unexpected World Tracing output: {points.shape}')
                    output = Path(request['output']) / f'{index}.npy'
                    np.save(output, points[:, content])
                    outputs.append(str(output))
                    del xyz, mask, points
            print(json.dumps({'outputs': outputs}), file=protocol, flush=True)
        except Exception as exc:
            traceback.print_exc(file=sys.stderr)
            print(json.dumps({'error': str(exc)}), file=protocol, flush=True)


if __name__ == '__main__':
    main()
