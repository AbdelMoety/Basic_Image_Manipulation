#!/usr/bin/env python3
"""
Adds the Viola-Jones face detection feature to the project.

Run once from the project root (the folder that contains manage.py and frontend/):

    python apply_face_detection.py

It edits 5 existing files in place. Each edit is an exact-text replacement that is checked first
(it aborts without touching anything if a spot is not found exactly once), and the script is
idempotent: running it again does nothing. Files are only written after ALL edits succeeded.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
# text that only exists in a file once it has been patched
MARKS = {
    "vision_tools/processing.py": "face_detection",
    "vision_tools/api_views.py": "face_detect",
    "frontend/src/app/models/operation.model.ts": "face_scale",
    "frontend/src/app/app.component.ts": "showFace",
    "frontend/src/app/app.component.html": "showFace",
}

# (file, [(anchor, replacement), ...])
EDITS = {}
 
# ------------------------------------------------------------------ backend: processing.py
EDITS["vision_tools/processing.py"] = [
    ("from . import spectral_local\n",
     "from . import spectral_local\nfrom . import face_detection\n"),

    ('CORNER_OPS = ("harris", "lambda_minus")\n',
     'CORNER_OPS = ("harris", "lambda_minus")\n'
     'FACE_OPS = ("face_detect", "face_crops")                         # face_detection_viola_jones.ipynb (code in face_detection.py)\n'),

    ('    cl_width = int(float(request_post.get("cl_width") or utils.CLUSTER_DEFAULT_WIDTH))\n',
     '    cl_width = int(float(request_post.get("cl_width") or utils.CLUSTER_DEFAULT_WIDTH))\n'
     '    face_scale = float(request_post.get("face_scale") or face_detection.DEFAULT_SCALE_FACTOR)\n'
     '    face_neighbors = int(float(request_post.get("face_neighbors") or face_detection.DEFAULT_MIN_NEIGHBORS))\n'
     '    face_min_size = int(float(request_post.get("face_min_size") or face_detection.DEFAULT_MIN_SIZE))\n'
     '    face_equalize = request_post.get("face_equalize") in ("on", "true", "1", True)\n'
     '    face_profile = request_post.get("face_profile") in ("on", "true", "1", True)\n'),

    ('        elif operation in CORNER_OPS:\n',
     '        elif operation in FACE_OPS:\n'
     '            # Viola-Jones face detection (notebook code in face_detection.py). The cascades work on gray,\n'
     '            # which is converted inside; the colour upload is what the boxes are drawn on.\n'
     '            run_face = face_detection.run_face_detect if operation == "face_detect" else face_detection.run_face_crops\n'
     '            result_img, context["info"] = run_face(\n'
     '                img1, face_scale, face_neighbors, face_min_size, face_equalize, face_profile\n'
     '            )\n'
     '\n'
     '        elif operation in CORNER_OPS:\n'),
]

# ------------------------------------------------------------------ backend: api_views.py
EDITS["vision_tools/api_views.py"] = [
    ('        "label": "Region Growing (Automatic, no seeds)",\n'
     '        "group": "Unsupervised Segmentation (Clustering & Region Growing)",\n'
     '    },\n'
     ']\n',
     '        "label": "Region Growing (Automatic, no seeds)",\n'
     '        "group": "Unsupervised Segmentation (Clustering & Region Growing)",\n'
     '    },\n'
     '    {\n'
     '        "id": "face_detect",\n'
     '        "label": "Face Detection (Viola-Jones) - Boxes",\n'
     '        "group": "Face Detection (Viola-Jones)",\n'
     '    },\n'
     '    {\n'
     '        "id": "face_crops",\n'
     '        "label": "Face Detection (Viola-Jones) - Cropped Faces (100x100 gray)",\n'
     '        "group": "Face Detection (Viola-Jones)",\n'
     '    },\n'
     ']\n'),
]

# ------------------------------------------------------------------ frontend: operation.model.ts
EDITS["frontend/src/app/models/operation.model.ts"] = [
    ('  rg_min_pct: number;\n}\n',
     '  rg_min_pct: number;\n'
     '  face_scale: number;\n'
     '  face_neighbors: number;\n'
     '  face_min_size: number;\n'
     '  face_equalize: boolean;\n'
     '  face_profile: boolean;\n'
     '}\n'),
]

# ------------------------------------------------------------------ frontend: app.component.ts
EDITS["frontend/src/app/app.component.ts"] = [
    # server converts to gray -> hide the manual toggle
    ("  'harris',\n  'lambda_minus',\n]);\n",
     "  'harris',\n  'lambda_minus',\n  'face_detect',\n  'face_crops',\n]);\n"),

    ("const FIGURE_OPS = new Set(['plot_histograms', ...SIFT_OPS, ...CORNER_OPS, ...SEG_OPS, ...CLUSTER_OPS, ...SPECTRAL_OPS]);\n",
     "/** Viola-Jones face detection: gray conversion happens on the server. The cropped-faces sheet is a figure; the boxed image is a normal image. */\n"
     "const FACE_OPS = new Set(['face_detect', 'face_crops']);\n"
     "\n"
     "const FIGURE_OPS = new Set(['plot_histograms', 'face_crops', ...SIFT_OPS, ...CORNER_OPS, ...SEG_OPS, ...CLUSTER_OPS, ...SPECTRAL_OPS]);\n"),

    ("    cl_width: 100,\n  };\n",
     "    cl_width: 100,\n"
     "    face_scale: 1.1,\n"
     "    face_neighbors: 15,\n"
     "    face_min_size: 30,\n"
     "    face_equalize: true,\n"
     "    face_profile: true,\n"
     "  };\n"),

    ("  get showMeanShift(): boolean {\n    return this.op === 'meanshift_seg';\n  }\n",
     "  get showMeanShift(): boolean {\n    return this.op === 'meanshift_seg';\n  }\n"
     "  /** Both face operations share the Viola-Jones detector settings. */\n"
     "  get showFace(): boolean {\n    return FACE_OPS.has(this.op);\n  }\n"),

    ("this.showSift || this.showCorner || this.showSeg || this.showCluster || this.showGrayToggle\n",
     "this.showSift || this.showCorner || this.showSeg || this.showCluster || this.showFace || this.showGrayToggle\n"),

    ("    if (this.showAgglo) {\n      form.append('cl_linkage', this.params.cl_linkage);\n    }\n",
     "    if (this.showAgglo) {\n      form.append('cl_linkage', this.params.cl_linkage);\n    }\n"
     "    if (this.showFace) {\n"
     "      // Checkboxes: the backend treats a missing field as \"off\".\n"
     "      if (this.params.face_equalize) {\n        form.append('face_equalize', 'on');\n      }\n"
     "      if (this.params.face_profile) {\n        form.append('face_profile', 'on');\n      }\n"
     "    }\n"),

    ("      'cl_k', 'cl_quantile', 'cl_width',\n    ];\n",
     "      'cl_k', 'cl_quantile', 'cl_width',\n"
     "      'face_scale', 'face_neighbors', 'face_min_size',\n    ];\n"),
]

# ------------------------------------------------------------------ frontend: app.component.html
EDITS["frontend/src/app/app.component.html"] = [
    ("        @if (showHybridWeights) {\n",
     "        @if (showFace) {\n"
     "          <label class=\"row half\">\n"
     "            <span class=\"lbl\">Scale factor</span>\n"
     "            <input type=\"number\" [(ngModel)]=\"params.face_scale\" min=\"1.01\" max=\"2\" step=\"0.01\" />\n"
     "          </label>\n"
     "          <label class=\"row half\">\n"
     "            <span class=\"lbl\">Min neighbours</span>\n"
     "            <input type=\"number\" [(ngModel)]=\"params.face_neighbors\" min=\"1\" max=\"100\" step=\"1\" />\n"
     "          </label>\n"
     "          <label class=\"row half\">\n"
     "            <span class=\"lbl\">Min face size (px)</span>\n"
     "            <input type=\"number\" [(ngModel)]=\"params.face_min_size\" min=\"10\" max=\"500\" step=\"5\" />\n"
     "          </label>\n"
     "          <label class=\"check\">\n"
     "            <input type=\"checkbox\" [(ngModel)]=\"params.face_equalize\" name=\"face_equalize\" />\n"
     "            Histogram equalisation first (helps with uneven lighting)\n"
     "          </label>\n"
     "          <label class=\"check\">\n"
     "            <input type=\"checkbox\" [(ngModel)]=\"params.face_profile\" name=\"face_profile\" />\n"
     "            Also search for side-view (profile) faces\n"
     "          </label>\n"
     "          <p class=\"meta\">Too many false boxes: raise min neighbours or min size. Missing faces: lower min neighbours or the scale factor (e.g. 1.05). \"Cropped Faces\" cuts each detected face out as a 100×100 gray image.</p>\n"
     "        }\n"
     "        @if (showHybridWeights) {\n"),
]


def main() -> int:
    planned = {}
    for rel, edits in EDITS.items():
        path = ROOT / rel
        if not path.is_file():
            print(f"ERROR: {rel} not found. Run this script from the project root.")
            return 1
        raw = path.read_bytes().decode("utf-8")
        crlf = "\r\n" in raw
        text = raw.replace("\r\n", "\n")
        if MARKS[rel] in text:
            print(f"skip  {rel} (already patched)")
            continue
        for i, (anchor, new) in enumerate(edits, 1):
            n = text.count(anchor)
            if n != 1:
                print(f"ERROR: {rel}: edit #{i} anchor found {n} time(s), expected 1. Nothing was changed.\n"
                      f"       anchor starts with: {anchor.strip().splitlines()[0]!r}")
                return 1
            text = text.replace(anchor, new)
        planned[path] = text.replace("\n", "\r\n") if crlf else text

    for path, text in planned.items():
        path.write_bytes(text.encode("utf-8"))
        print(f"patched {path.relative_to(ROOT)}")
    print("done." if planned else "nothing to do.")
    return 0


if __name__ == "__main__":
    sys.exit(main())