#!/usr/bin/env python3
"""
Thorlabs CAD Asset Pipeline for SimuView.

Build-time utility that reads `thorlabs_parts.json`, searches official Thorlabs
product pages (and `thorlabs.com/drawings/...` links) for STEP (`.step` / `.stp`
/ `.zip` containing `.stp`) or STL (`.stl`) CAD downloads, and converts them into
lightweight, centered, web-ready `.glb` meshes under:
    public/models/thorlabs/<partNumber>.glb

Also supports:
- `--convert-dir <DIR>`: batch-convert locally downloaded Thorlabs `.step`, `.stp`,
  `.stl`, or `.zip` CAD files (e.g. downloaded from Thorlabs's SPA Support Documents
  tab) directly into `public/models/thorlabs/<PART>.glb`.
- `--convert-stl <STL_PATH>`: convert a local `.stl` waveguide chip export into `.glb`.

Resilience guarantees:
- Never crashes the whole batch if a single part fails to scrape, download,
  or convert.
- Detects client-side SPA shells cleanly without attempting to bypass any site gates.
- Gracefully handles missing optional dependencies (`requests`, `beautifulsoup4`,
  `cadquery`, `trimesh`) with clear installation instructions.
- Prints a clean summary table showing which parts were fetched/converted vs.
  which will automatically fall back to procedural Three.js geometry.
"""

from __future__ import annotations

import argparse
import io
import json
import re
import sys
import tempfile
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

# Optional third-party dependencies
try:
    import requests  # type: ignore
except ImportError:
    requests = None

try:
    from bs4 import BeautifulSoup  # type: ignore
except ImportError:
    BeautifulSoup = None

try:
    import trimesh  # type: ignore
except ImportError:
    trimesh = None

try:
    import cadquery as cq  # type: ignore
except ImportError:
    cq = None


DEFAULT_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/124.0.0.0 Safari/537.36 SimuView-CAD-Fetcher/1.1"
)
DEFAULT_TIMEOUT_SECONDS = 25

CAD_LINK_PATTERN = re.compile(
    r"""(?i)(?:https?://[^\s"'<>]+|/[^\s"'<>]+)\.(?:step|stp|stl)(?:\.zip)?(?:\?[^\s"'<>]*)?"""
)
DRAWINGS_LINK_PATTERN = re.compile(
    r"""(?i)(?:https?://[^\s"'<>]*thorlabs\.com)?/drawings/[^\s"'<>]+\.(?:step|stp|stl|zip)(?:\?[^\s"'<>]*)?"""
)
ZIP_CAD_HINT_PATTERN = re.compile(
    r"""(?i)(?:step|stp|stl|3d|cad)[^\s"'<>]*\.zip(?:\?[^\s"'<>]*)?"""
)
HREF_PATTERN = re.compile(r"""(?i)href\s*=\s*["']([^"']+)["']""")


@dataclass
class PartResult:
    part_number: str
    name: str
    target_glb: Path
    status: str  # "fetched", "converted", "cached", "dry-run", "fallback"
    detail: str


def resolve_repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


def load_manifest(manifest_path: Path) -> list[dict[str, Any]]:
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")
    with manifest_path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    parts = data.get("parts")
    if not isinstance(parts, list):
        raise ValueError(f"Manifest {manifest_path} must contain a top-level 'parts' list.")
    return parts


def http_get_bytes(url: str, timeout: int = DEFAULT_TIMEOUT_SECONDS) -> tuple[bytes, str]:
    """Fetch raw bytes from a URL using requests if available, else urllib."""
    headers = {
        "User-Agent": DEFAULT_USER_AGENT,
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.9",
    }
    if requests is not None:
        resp = requests.get(url, headers=headers, timeout=timeout, allow_redirects=True)
        resp.raise_for_status()
        return resp.content, resp.url

    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read(), resp.geturl()


def is_spa_shell(html_text: str) -> bool:
    """Detect Thorlabs's lightweight client-side Vue SPA shell (<div id=\"app\">)."""
    return len(html_text) < 4096 and 'id="app"' in html_text and "/assets/index-" in html_text


def find_cad_download_url(html_text: str, base_url: str, part_number: str) -> Optional[str]:
    """Search a Thorlabs product page for an official STEP (.step/.stp/.zip) or STL (.stl) CAD link."""
    candidates: list[tuple[int, str]] = []
    part_lower = part_number.lower()

    raw_links: list[tuple[str, str]] = []
    if BeautifulSoup is not None:
        soup = BeautifulSoup(html_text, "html.parser")
        for tag in soup.find_all("a", href=True):
            href = str(tag["href"]).strip()
            label = tag.get_text(" ", strip=True)
            raw_links.append((href, label))
    else:
        for match in HREF_PATTERN.finditer(html_text):
            raw_links.append((match.group(1).strip(), ""))

    for href, label in raw_links:
        if not href or href.startswith("#") or href.lower().startswith("javascript:"):
            continue
        abs_url = urllib.parse.urljoin(base_url, href)
        combined = f"{abs_url} {label}".lower()

        score = 0
        if re.search(r"\.(?:step|stp)(?:\?|$)", abs_url, re.IGNORECASE):
            score += 100
        elif re.search(r"\.stl(?:\?|$)", abs_url, re.IGNORECASE):
            score += 98
        elif re.search(r"\.(?:step|stp|stl)\.zip(?:\?|$)", abs_url, re.IGNORECASE):
            score += 95
        elif abs_url.lower().endswith(".zip") and ("step" in combined or "stp" in combined or "stl" in combined):
            score += 85
        elif ("step" in combined or "stp" in combined or "stl" in combined) and (
            "cad" in combined or "drawing" in combined or "download" in combined
        ):
            score += 70

        if score > 0:
            if part_lower in abs_url.lower():
                score += 20
            if "/drawings/" in abs_url.lower():
                score += 15
            if "solidworks" in combined or "iges" in combined:
                score -= 30
            candidates.append((score, abs_url))

    # Fallback regex scans across raw HTML (catches embedded URLs and /drawings/ links)
    for pattern, base_score in (
        (DRAWINGS_LINK_PATTERN, 105),
        (CAD_LINK_PATTERN, 90),
        (ZIP_CAD_HINT_PATTERN, 75),
    ):
        for match in pattern.finditer(html_text):
            abs_url = urllib.parse.urljoin(base_url, match.group(0))
            score = base_score + (15 if part_lower in abs_url.lower() else 0)
            candidates.append((score, abs_url))

    if not candidates:
        return None

    candidates.sort(key=lambda item: item[0], reverse=True)
    return candidates[0][1]


def extract_cad_from_payload(payload: bytes, source_url: str, temp_dir: Path, part_number: str) -> Path:
    """Write a downloaded STEP/STL file or extract the first .stp/.step/.stl from a .zip archive."""
    clean_url = source_url.lower().split("?")[0]
    is_zip = clean_url.endswith(".zip") or zipfile.is_zipfile(io.BytesIO(payload))
    if is_zip:
        with zipfile.ZipFile(io.BytesIO(payload)) as zf:
            cad_members = [
                name for name in zf.namelist()
                if name.lower().endswith((".step", ".stp", ".stl")) and not name.startswith("__MACOSX/")
            ]
            if not cad_members:
                raise ValueError(f"ZIP archive from {source_url} did not contain any .step/.stp/.stl files.")
            chosen = cad_members[0]
            ext = Path(chosen).suffix.lower()
            extracted_path = temp_dir / f"{part_number}{ext}"
            extracted_path.write_bytes(zf.read(chosen))
            return extracted_path

    # Basic sanity check that we did not receive an HTML error page instead of CAD data
    head = payload[:512].lstrip()
    if head.startswith(b"<!DOCTYPE") or head.startswith(b"<html") or head.startswith(b"<HTML"):
        raise ValueError(f"URL {source_url} returned HTML instead of a STEP/STL CAD file.")

    ext = ".stl" if clean_url.endswith(".stl") else ".step"
    cad_path = temp_dir / f"{part_number}{ext}"
    cad_path.write_bytes(payload)
    return cad_path


def _check_conversion_dependencies(need_step: bool = True) -> tuple[bool, str]:
    missing = []
    if trimesh is None:
        missing.append("trimesh")
    if need_step and cq is None:
        missing.append("cadquery")
    if missing:
        hint = (
            f"Missing optional CAD conversion dependencies: {', '.join(missing)}. "
            "Install with: pip install -r scripts/requirements.txt "
            "(or `conda install -c conda-forge cadquery trimesh` on Python 3.11/3.12)."
        )
        return False, hint
    return True, ""


def _normalize_and_export_glb(mesh: Any, glb_path: Path, scale: float = 0.1, center: bool = True) -> int:
    """Center, scale, and export a trimesh object to a binary glTF (.glb) file. Returns byte size."""
    if center and hasattr(mesh, "centroid"):
        mesh.apply_translation(-mesh.centroid)
    if scale != 1.0:
        mesh.apply_scale(scale)

    glb_path.parent.mkdir(parents=True, exist_ok=True)
    mesh.export(str(glb_path), file_type="glb")
    return glb_path.stat().st_size


def convert_cad_to_glb(
    cad_path: Path,
    glb_path: Path,
    scale: float = 0.1,
    tolerance: float = 0.2,
    angular_tolerance: float = 0.3,
) -> int:
    """
    Convert a STEP (.step/.stp) or STL (.stl) file into a centered, web-ready GLB mesh.
    Returns the output GLB size in bytes.
    """
    ext = cad_path.suffix.lower()
    if ext == ".stl":
        return convert_local_stl_to_glb(cad_path, glb_path, scale=scale)

    if cq is None and trimesh is None:
        _, hint = _check_conversion_dependencies(need_step=True)
        raise RuntimeError(hint)

    with tempfile.TemporaryDirectory(prefix="simuview_step_") as tmp:
        tmp_stl = Path(tmp) / f"{cad_path.stem}.stl"

        if cq is not None:
            shape = cq.importers.importStep(str(cad_path))
            cq.exporters.export(
                shape,
                str(tmp_stl),
                exportType="STL",
                tolerance=tolerance,
                angularTolerance=angular_tolerance,
            )
            if trimesh is None:
                raise RuntimeError(
                    "CadQuery tessellated the STEP file, but `trimesh` is required to export .glb. "
                    "Install with: pip install trimesh"
                )
            mesh = trimesh.load(str(tmp_stl), force="mesh")
        else:
            try:
                mesh = trimesh.load(str(cad_path), force="mesh")
            except Exception as exc:
                raise RuntimeError(
                    "Direct STEP loading via trimesh failed because `cadquery` is not installed. "
                    "Install cadquery (`conda install -c conda-forge cadquery`)."
                ) from exc

        return _normalize_and_export_glb(mesh, glb_path, scale=scale, center=True)


def convert_local_stl_to_glb(stl_path: Path, glb_path: Path, scale: float = 1.0) -> int:
    """Helper to convert a local .stl file into a centered, web-ready .glb mesh."""
    if not stl_path.is_file():
        raise FileNotFoundError(f"Input STL file not found: {stl_path}")
    if trimesh is None:
        raise RuntimeError(
            "`trimesh` is required to convert local .stl files to .glb. "
            "Install with: pip install trimesh"
        )

    mesh = trimesh.load(str(stl_path), force="mesh")
    return _normalize_and_export_glb(mesh, glb_path, scale=scale, center=True)


def convert_local_directory(
    input_dir: Path,
    manifest_parts: list[dict[str, Any]],
    out_dir: Path,
    dry_run: bool,
    force: bool,
) -> list[PartResult]:
    """Batch-convert manually downloaded Thorlabs .step/.stp/.stl/.zip files in input_dir."""
    if not input_dir.is_dir():
        raise FileNotFoundError(f"Input CAD directory not found: {input_dir}")

    scale_by_part = {
        str(e.get("partNumber", "")).strip().upper(): float((e.get("scaleHint") or {}).get("sceneScale", 0.1))
        for e in manifest_parts
    }
    name_by_part = {
        str(e.get("partNumber", "")).strip().upper(): str(e.get("name", ""))
        for e in manifest_parts
    }

    cad_files = sorted(
        p for p in input_dir.iterdir()
        if p.is_file() and p.suffix.lower() in {".step", ".stp", ".stl", ".zip"}
    )
    results: list[PartResult] = []
    for cad_file in cad_files:
        part_num = cad_file.stem.upper()
        target_glb = out_dir / f"{part_num}.glb"
        scale = scale_by_part.get(part_num, 0.1)
        name = name_by_part.get(part_num, part_num)

        if target_glb.is_file() and not force:
            results.append(PartResult(part_num, name, target_glb, "cached", "Existing .glb kept"))
            continue

        if dry_run:
            results.append(PartResult(part_num, name, target_glb, "dry-run", f"Would convert {cad_file.name} -> {target_glb.name}"))
            continue

        try:
            with tempfile.TemporaryDirectory(prefix=f"simuview_local_{part_num}_") as tmp:
                if cad_file.suffix.lower() == ".zip":
                    extracted = extract_cad_from_payload(cad_file.read_bytes(), cad_file.name, Path(tmp), part_num)
                    size_bytes = convert_cad_to_glb(extracted, target_glb, scale=scale)
                else:
                    size_bytes = convert_cad_to_glb(cad_file, target_glb, scale=scale)
            results.append(
                PartResult(part_num, name, target_glb, "converted", f"Converted {cad_file.name} ({size_bytes / 1024:.1f} KB)")
            )
        except Exception as exc:
            results.append(PartResult(part_num, name, target_glb, "fallback", f"{exc} -> procedural fallback"))

    return results


def process_part(
    entry: dict[str, Any],
    out_dir: Path,
    dry_run: bool,
    force: bool,
    timeout: int,
) -> PartResult:
    part_number = str(entry.get("partNumber", "")).strip()
    name = str(entry.get("name", part_number)).strip()
    target_glb = out_dir / f"{part_number}.glb"
    product_url = str(
        entry.get("thorlabsUrl")
        or f"https://www.thorlabs.com/thorproduct.cfm?partnumber={urllib.parse.quote(part_number)}"
    )
    scale_hint = entry.get("scaleHint") or {}
    scene_scale = float(scale_hint.get("sceneScale", 0.1)) if isinstance(scale_hint, dict) else 0.1

    if target_glb.is_file() and not force:
        return PartResult(
            part_number=part_number,
            name=name,
            target_glb=target_glb,
            status="cached",
            detail="Existing .glb kept (use --force to re-download)",
        )

    if dry_run:
        return PartResult(
            part_number=part_number,
            name=name,
            target_glb=target_glb,
            status="dry-run",
            detail=f"Would fetch {product_url} -> {target_glb.name} (scale={scene_scale})",
        )

    try:
        html_bytes, resolved_url = http_get_bytes(product_url, timeout=timeout)
        html_text = html_bytes.decode("utf-8", errors="replace")

        if is_spa_shell(html_text):
            return PartResult(
                part_number=part_number,
                name=name,
                target_glb=target_glb,
                status="fallback",
                detail="Thorlabs SPA shell (download STEP manually & run --convert-dir) -> procedural fallback",
            )

        cad_url = find_cad_download_url(html_text, resolved_url, part_number)
        if not cad_url:
            return PartResult(
                part_number=part_number,
                name=name,
                target_glb=target_glb,
                status="fallback",
                detail="No direct STEP/STL CAD link found on product page -> procedural fallback",
            )

        cad_payload, final_cad_url = http_get_bytes(cad_url, timeout=timeout)
        with tempfile.TemporaryDirectory(prefix=f"simuview_{part_number}_") as tmp:
            cad_file = extract_cad_from_payload(cad_payload, final_cad_url, Path(tmp), part_number)
            size_bytes = convert_cad_to_glb(cad_file, target_glb, scale=scene_scale)

        return PartResult(
            part_number=part_number,
            name=name,
            target_glb=target_glb,
            status="fetched",
            detail=f"Converted {cad_file.suffix.upper()} -> {target_glb.name} ({size_bytes / 1024:.1f} KB)",
        )
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        return PartResult(
            part_number=part_number,
            name=name,
            target_glb=target_glb,
            status="fallback",
            detail=f"Network/fetch error ({exc.__class__.__name__}: {exc}) -> procedural fallback",
        )
    except Exception as exc:
        return PartResult(
            part_number=part_number,
            name=name,
            target_glb=target_glb,
            status="fallback",
            detail=f"{exc} -> procedural fallback",
        )


def print_summary_table(results: list[PartResult]) -> None:
    headers = ("Part Number", "Status", "Target GLB", "Details")
    rows = [
        (r.part_number, r.status.upper(), r.target_glb.name, r.detail)
        for r in results
    ]

    widths = [
        max(len(headers[i]), *(len(row[i]) for row in rows)) if rows else len(headers[i])
        for i in range(len(headers))
    ]
    widths[3] = min(widths[3], 84)

    sep = "+-" + "-+-".join("-" * w for w in widths) + "-+"
    fmt = "| " + " | ".join(f"{{:<{w}}}" for w in widths) + " |"

    print()
    print(sep)
    print(fmt.format(*headers))
    print(sep)
    for row in rows:
        clipped = (row[0], row[1], row[2], row[3][: widths[3]])
        print(fmt.format(*clipped))
    print(sep)

    counts = {
        "fetched": sum(1 for r in results if r.status in ("fetched", "converted")),
        "cached": sum(1 for r in results if r.status == "cached"),
        "dry-run": sum(1 for r in results if r.status == "dry-run"),
        "fallback": sum(1 for r in results if r.status == "fallback"),
    }
    print(
        f"Summary: total={len(results)} | fetched/converted={counts['fetched']} | "
        f"cached={counts['cached']} | dry-run={counts['dry-run']} | "
        f"fallback-to-procedural={counts['fallback']}"
    )


def build_arg_parser() -> argparse.ArgumentParser:
    repo_root = resolve_repo_root()
    parser = argparse.ArgumentParser(
        prog="fetch_thorlabs_models.py",
        description=(
            "Fetch official Thorlabs STEP/STL CAD models listed in thorlabs_parts.json "
            "and convert them into lightweight, centered .glb assets for SimuView."
        ),
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=repo_root / "thorlabs_parts.json",
        help="Path to thorlabs_parts.json manifest (default: <repo>/thorlabs_parts.json).",
    )
    parser.add_argument(
        "--part",
        action="append",
        dest="parts",
        metavar="PART",
        help="Filter to one or more specific Thorlabs part numbers (can be repeated, e.g. --part MB1224 --part PAF2-7C).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=repo_root / "public" / "models" / "thorlabs",
        help="Output directory for generated .glb files (default: public/models/thorlabs).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="List planned fetch/conversion targets without making network requests or writing files.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download and overwrite existing .glb files in --out-dir.",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=DEFAULT_TIMEOUT_SECONDS,
        help=f"HTTP request timeout in seconds (default: {DEFAULT_TIMEOUT_SECONDS}).",
    )
    parser.add_argument(
        "--convert-dir",
        type=Path,
        default=None,
        metavar="CAD_DIR",
        help="Batch-convert local .step/.stp/.stl/.zip files in CAD_DIR into public/models/thorlabs/<PART>.glb.",
    )
    parser.add_argument(
        "--convert-stl",
        type=Path,
        default=None,
        metavar="STL_PATH",
        help="Optional helper: convert a local waveguide chip .stl file into a web-ready .glb and exit.",
    )
    parser.add_argument(
        "--stl-out",
        type=Path,
        default=None,
        metavar="GLB_PATH",
        help="Output .glb path for --convert-stl (default: <out-dir>/waveguide_chip.glb).",
    )
    parser.add_argument(
        "--stl-scale",
        type=float,
        default=1.0,
        help="Uniform scale factor applied when using --convert-stl (default: 1.0).",
    )
    return parser


def main(argv: Optional[list[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    # Optional local STL waveguide chip conversion mode
    if args.convert_stl is not None:
        stl_out = args.stl_out or (args.out_dir / "waveguide_chip.glb")
        if args.dry_run:
            print(f"[dry-run] Would convert local STL {args.convert_stl} -> {stl_out} (scale={args.stl_scale})")
            return 0
        try:
            size_bytes = convert_local_stl_to_glb(args.convert_stl, stl_out, scale=args.stl_scale)
            print(f"[ok] Converted local STL {args.convert_stl} -> {stl_out} ({size_bytes / 1024:.1f} KB)")
            return 0
        except Exception as exc:
            print(f"[error] Failed to convert STL {args.convert_stl}: {exc}", file=sys.stderr)
            return 1

    try:
        manifest_parts = load_manifest(args.manifest)
    except Exception as exc:
        print(f"[error] Could not load manifest: {exc}", file=sys.stderr)
        return 1

    # Optional local CAD directory batch conversion mode
    if args.convert_dir is not None:
        if not args.dry_run:
            args.out_dir.mkdir(parents=True, exist_ok=True)
        try:
            results = convert_local_directory(
                input_dir=args.convert_dir,
                manifest_parts=manifest_parts,
                out_dir=args.out_dir,
                dry_run=args.dry_run,
                force=args.force,
            )
            print_summary_table(results)
            return 0
        except Exception as exc:
            print(f"[error] Failed to convert local CAD directory: {exc}", file=sys.stderr)
            return 1

    if args.parts:
        requested = {p.strip().upper() for p in args.parts}
        selected = [
            entry for entry in manifest_parts
            if str(entry.get("partNumber", "")).strip().upper() in requested
        ]
        missing_parts = requested - {str(e.get("partNumber", "")).strip().upper() for e in selected}
        if missing_parts:
            print(
                f"[warn] Part(s) not found in manifest {args.manifest.name}: {', '.join(sorted(missing_parts))}",
                file=sys.stderr,
            )
    else:
        selected = manifest_parts

    if not selected:
        print("[warn] No matching parts to process.")
        return 0

    if not args.dry_run:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        deps_ok, deps_hint = _check_conversion_dependencies(need_step=True)
        if not deps_ok:
            print(f"[warn] {deps_hint}")

    print(
        f"SimuView Thorlabs CAD Pipeline | manifest={args.manifest} | "
        f"out_dir={args.out_dir} | parts={len(selected)} | dry_run={args.dry_run}"
    )

    results: list[PartResult] = []
    for entry in selected:
        result = process_part(
            entry=entry,
            out_dir=args.out_dir,
            dry_run=args.dry_run,
            force=args.force,
            timeout=args.timeout,
        )
        results.append(result)

    print_summary_table(results)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
