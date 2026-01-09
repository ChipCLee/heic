#!/usr/bin/env python3
import argparse
import sys


DEPTH_AUX_TYPES = {
    "urn:com:apple:photo:2020:aux:depth",
    "urn:com:apple:photo:2020:aux:disparity",
    "urn:com:apple:photo:2020:aux:confidence",
    "com.apple.depth",
    "depth",
    "disparity",
    "confidence",
}


def load_heif(path):
    try:
        import pillow_heif
    except Exception as exc:
        raise RuntimeError(
            "pillow-heif is required. Install with: pip install pillow-heif"
        ) from exc

    for name in ("open_heif", "read_heif"):
        if hasattr(pillow_heif, name):
            return getattr(pillow_heif, name)(path)
    if hasattr(pillow_heif, "HeifFile"):
        return pillow_heif.HeifFile(path)
    raise RuntimeError("Unsupported pillow-heif version; cannot open HEIC.")


def get_aux_images(heif_file):
    if hasattr(heif_file, "auxiliary_images"):
        return heif_file.auxiliary_images
    if hasattr(heif_file, "get_auxiliary_images"):
        return heif_file.get_auxiliary_images()
    info = getattr(heif_file, "info", None)
    if isinstance(info, dict):
        for key in ("auxiliary_images", "aux", "auxiliary"):
            if key in info:
                return info[key]
    return []


def iter_aux_items(aux_images):
    if isinstance(aux_images, dict):
        for aux_type, aux_img in aux_images.items():
            yield aux_type, aux_img
        return
    for item in aux_images or []:
        if isinstance(item, dict):
            aux_type = item.get("type") or item.get("aux_type")
            aux_img = item.get("image") or item.get("aux_image") or item
            yield aux_type, aux_img
        else:
            aux_type = getattr(item, "type", None) or getattr(item, "aux_type", None)
            yield aux_type, item


def aux_to_pillow(aux_img):
    try:
        from PIL import Image
    except Exception:
        raise RuntimeError("Pillow is required. Install with: pip install Pillow")

    if isinstance(aux_img, list):
        if not aux_img:
            raise RuntimeError("Auxiliary image list is empty.")
        return aux_to_pillow(aux_img[0])
    if hasattr(aux_img, "image") and aux_img is not getattr(aux_img, "image"):
        try:
            return aux_to_pillow(aux_img.image)
        except Exception:
            pass
    if hasattr(aux_img, "to_pillow"):
        return aux_img.to_pillow()
    if hasattr(aux_img, "to_pil"):
        return aux_img.to_pil()
    if hasattr(aux_img, "mode") and hasattr(aux_img, "size") and hasattr(aux_img, "data"):
        return Image.frombytes(aux_img.mode, aux_img.size, aux_img.data, "raw")

    data = getattr(aux_img, "data", None)
    width = getattr(aux_img, "width", None)
    height = getattr(aux_img, "height", None)
    if data is not None and width and height:
        size = (int(width), int(height))
        mode = getattr(aux_img, "mode", None)
        if mode is None:
            channels = (
                getattr(aux_img, "n_channels", None)
                or getattr(aux_img, "channels", None)
                or getattr(aux_img, "num_channels", None)
            )
            bit_depth = (
                getattr(aux_img, "bit_depth", None)
                or getattr(aux_img, "bits_per_pixel", None)
                or getattr(aux_img, "bpp", None)
            )
            if channels in (None, 1):
                if bit_depth == 16:
                    mode = "I;16"
                elif bit_depth == 32:
                    mode = "F"
                else:
                    mode = "L"
        if mode:
            stride = (
                getattr(aux_img, "stride", None)
                or getattr(aux_img, "bytes_per_line", None)
                or getattr(aux_img, "line_size", None)
            )
            if stride:
                return Image.frombytes(mode, size, data, "raw", mode, int(stride))
            return Image.frombytes(mode, size, data, "raw")

    raise RuntimeError("Unsupported auxiliary image type; cannot convert to PIL image.")


def resolve_aux_image(heif_file, aux_type, aux_img):
    if isinstance(aux_img, list) and aux_img and isinstance(aux_img[0], int):
        if hasattr(heif_file, "get_aux_image"):
            item_id = aux_img[0]
            try:
                return heif_file.get_aux_image(item_id)
            except TypeError:
                return heif_file.get_aux_image(aux_type)
    return aux_img


def find_depth_aux(heif_file):
    aux_images = get_aux_images(heif_file)
    found = []
    for aux_type, aux_img in iter_aux_items(aux_images):
        aux_type_norm = (aux_type or "").lower()
        if aux_type_norm in DEPTH_AUX_TYPES or "depth" in aux_type_norm:
            found.append((aux_type or "depth", aux_img))
        else:
            found.append((aux_type or "unknown", aux_img))
    return found


def print_metadata_summary(heif_file):
    info = getattr(heif_file, "info", None)
    if isinstance(info, dict):
        keys = sorted(info.keys())
        print("HEIF info keys:", ", ".join(keys))

    metadata = getattr(heif_file, "metadata", None)
    if not metadata:
        return
    print("Metadata entries:", len(metadata))
    for entry in metadata:
        if not isinstance(entry, dict):
            print(" - metadata:", type(entry))
            continue
        mtype = entry.get("type") or entry.get("mime") or entry.get("content_type")
        data = entry.get("data")
        size = len(data) if isinstance(data, (bytes, bytearray)) else None
        print(f" - {mtype or 'unknown'} ({size or 'n/a'} bytes)")


def depth_stats(pil_img):
    try:
        import numpy as np
    except Exception:
        np = None

    if np is None:
        return None
    arr = np.array(pil_img)
    return {
        "dtype": str(arr.dtype),
        "min": float(arr.min()),
        "max": float(arr.max()),
    }


def main():
    parser = argparse.ArgumentParser(
        description="Read HEIC and extract LiDAR/depth auxiliary image."
    )
    parser.add_argument("path", default="classic-car.heic", help="Path to HEIC file")
    parser.add_argument(
        "--depth-out",
        default="depth.png",
        help="Output path for depth map image (default: depth.png)",
    )
    args = parser.parse_args()

    heif_file = load_heif(args.path)

    print_metadata_summary(heif_file)

    depth_candidates = find_depth_aux(heif_file)
    if not depth_candidates:
        print("No auxiliary images found. This file may not contain LiDAR depth.")
        return 1

    depth_img = None
    depth_type = None
    for aux_type, aux_img in depth_candidates:
        if aux_type == "urn:com:apple:photo:2019:aux:semanticskinmatte":
            aux_img = resolve_aux_image(heif_file, aux_type, aux_img)
            pil_img = aux_to_pillow(aux_img)
            pil_img.save("skin_matte.png")
            break
        if aux_type == "urn:com:apple:photo:2020:aux:hdrgainmap":
            aux_img = resolve_aux_image(heif_file, aux_type, aux_img)
            pil_img = aux_to_pillow(aux_img)
            pil_img.save("hdrgainmap.png")
            break
        aux_type_norm = (aux_type or "").lower()
        if aux_type_norm in DEPTH_AUX_TYPES or "depth" in aux_type_norm:
            depth_type = aux_type
            depth_img = aux_img
            break

    if depth_img is None:
        print("Aux images found, but no depth-like type detected.")
        for aux_type, _ in depth_candidates:
            print(" - aux type:", aux_type)
        return 1

    pil_img = aux_to_pillow(depth_img)
    print("Depth image size:", pil_img.size, "mode:", pil_img.mode)
    stats = depth_stats(pil_img)
    if stats:
        print("Depth stats:", stats)
    else:
        print("Depth stats: install numpy for min/max values.")

    pil_img.save(args.depth_out)
    print("Saved depth map to:", args.depth_out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
