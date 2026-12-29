"""Rich tasks. Only request text is sent to either arm."""

from pathlib import Path

BASE = "9d8f9a372cc5916fd4781fec207ced7ddac2f08f"
DATA = Path(__file__).resolve().parents[1] / "data"
# Task ID -> request (None reads archived request).
TASKS = {
    "checklist": None,
    "windows": None,
    "links": None,
    "prefix": "Add Text.remove_prefix(prefix). Remove one matching leading string in place, shifting and clipping style spans. Empty or absent prefixes do nothing.",
    "hex": "Support CSS three-digit #RGB shorthand in Color.parse and Style.parse. Expand each digit twice, accept mixed case, and keep rejecting malformed hex.",
    "binary": "Add rich.filesize.binary with the same precision, separator and byte formatting as decimal but IEC powers of 1024 from KiB through YiB. Export it publicly.",
    "width": "Measurement.with_maximum should treat a negative width as zero, leave the original unchanged and retain current behavior for nonnegative widths.",
    "padding": "Expose read-only horizontal and vertical properties on Padding summing the current left/right and top/bottom respectively. Reflect later changes to individual sides.",
    "split": "Make Text.split raise ValueError on an empty separator, including for empty text and include_separator=True. Keep literal separator splitting unchanged.",
    "contrast": "Add ColorTriplet.contrast_ratio(other) returning WCAG relative luminance contrast as a float. Use sRGB cutoff 0.04045, coefficients 0.2126, 0.7152, 0.0722 and (lighter + .05)/(darker + .05).",
}
ARCHIVE = {"checklist": "a", "windows": "b", "links": "c"}


def request(task):
    prompt = TASKS[task]
    if prompt is None:
        prompt = (DATA / f"exp3-task_{ARCHIVE[task]}.txt").read_text(encoding="utf8")
    return (
        prompt.strip()
        + "\nInclude automated regression tests. Use reasonable defaults and finalize the scope without follow-up questions."
    )
