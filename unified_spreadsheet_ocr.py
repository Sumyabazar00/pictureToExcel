"""
Unified Spreadsheet OCR Pipeline (fixed):
- Ensures temp dir exists per-image (fixes missing temp files across multiple inputs)
- More robust PaddleOCR handling (tries ocr(...), ocr(..., cls=False), predict(...) variants)
- Does not remove temp directory (only deletes per-image files)
- Keeps the --mongolian-clean and directory / sorting behaviors you already had
"""
import os
import sys
import warnings
import re
import cv2
import numpy as np
import pandas as pd
import argparse
import pytesseract
from paddleocr import PaddleOCR

if sys.platform == "win32":
    pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'

warnings.filterwarnings("ignore")

# ---------- CONFIG ----------
THRESHOLD_RATIO = 0.5
PADDING = 4
LINE_WIDTH_MAX = 3
LINE_HEIGHT_FRAC = 0.92
LINE_THRESHOLD_RATIO = 0.6

H_PROJ_THRESH = 0.0001
MIN_ROW_HEIGHT = 4
MARGIN = 1
TESSERACT_PSM = 7
TESS_LANG = "mon"
MIN_FG_RATIO = 0.001
MIN_ROW_PX = 3

DEFAULT_CLEANING_PATTERNS = [
    (r'//+', '/'),        # Multiple slashes -> single slash
    (r'\.+', ''),         # Remove dots
    (r'\s+', ' '),        # Multiple spaces -> single space
    (r'^\s+|\s+$', ''),   # Trim whitespace
]

FINAL_COLUMN_ORDER = [
    "created_at", "manufacturer", "model", "build_year",
    "part", "repair_price", "vendor", "unique_no"
]

_CYRIL_RANGE = '\u0400-\u052F'

IMAGE_EXTS = {'.png', '.jpg', '.jpeg', '.tif', '.tiff', '.bmp', '.webp'}


class SpreadsheetOCR:
    def __init__(self, temp_dir="temp_columns", cleaning_patterns=None, mongolian_clean=False):
        self.temp_dir = temp_dir
        self.cleaning_patterns = cleaning_patterns or DEFAULT_CLEANING_PATTERNS
        self.ocr_paddle = None
        self.mongolian_clean = mongolian_clean
        # Create temp dir initially
        os.makedirs(self.temp_dir, exist_ok=True)

    # --- column extraction ---
    def extract_columns(self, input_path):
        """Extract columns from spreadsheet image"""
        print(f"Extracting columns from {input_path}...")
        # ensure temp dir exists (fixes the case where it was removed previously)
        os.makedirs(self.temp_dir, exist_ok=True)

        img = cv2.imread(input_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise FileNotFoundError(f"Couldn't open {input_path}")
        H, W = img.shape

        # Binarize
        _, binary = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

        projection = np.sum(binary > 0, axis=0).astype(np.int32)
        if projection.max() == 0:
            raise RuntimeError("No foreground pixels found")

        proj_norm = projection.astype(np.float32) / projection.max()
        candidates = np.where(proj_norm > THRESHOLD_RATIO)[0]

        # Group separators
        separators = []
        if candidates.size > 0:
            start = candidates[0]
            for i in range(1, len(candidates)):
                if candidates[i] != candidates[i-1] + 1:
                    mid = (start + candidates[i-1]) // 2
                    separators.append(int(mid))
                    start = candidates[i]
            mid = (start + candidates[-1]) // 2
            separators.append(int(mid))

        # Compute column boundaries
        cols = []
        prev = -1
        for s in separators:
            left = prev + 1
            right = s - 1
            if right >= left:
                cols.append((left, right))
            prev = s

        left = prev + 1
        right = W - 1
        if right >= left:
            cols.append((left, right))

        if len(cols) == 0:
            cols = [(0, W - 1)]

        # Expand columns with padding
        expanded_cols = []
        for i, (l, r) in enumerate(cols):
            l2 = max(0, l - PADDING)
            r2 = min(W - 1, r + PADDING)
            if expanded_cols:
                prev_l, prev_r = expanded_cols[-1]
                if l2 <= prev_r:
                    l2 = prev_r + 1
            if l2 <= r2:
                expanded_cols.append((l2, r2))

        # Save column images and verify write
        column_paths = []
        for idx, (l, r) in enumerate(expanded_cols, start=1):
            crop = img[:, l:r+1]
            clean_crop, _ = self._remove_vertical_separators(crop.copy())

            col_path = os.path.join(self.temp_dir, f"col_{idx:02d}.png")
            ok = cv2.imwrite(col_path, clean_crop)
            if not ok:
                # critical: writing failed (likely because folder missing / permission); raise explicit error
                raise OSError(f"Failed to write temporary column image: {col_path}")
            column_paths.append(col_path)

        print(f"Extracted {len(column_paths)} columns")
        return column_paths

    def _remove_vertical_separators(self, gray_crop):
        h, w = gray_crop.shape
        _, bin_crop = cv2.threshold(gray_crop, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        col_proj = np.sum(bin_crop > 0, axis=0)
        if col_proj.max() == 0:
            return gray_crop, []
        proj_norm_local = col_proj.astype(np.float32) / col_proj.max()
        cand = np.where(proj_norm_local > LINE_THRESHOLD_RATIO)[0]
        removed_positions = []
        if cand.size > 0:
            start = cand[0]
            groups = []
            for i in range(1, len(cand)):
                if cand[i] != cand[i-1] + 1:
                    groups.append((start, cand[i-1]))
                    start = cand[i]
            groups.append((start, cand[-1]))
            for (s, e) in groups:
                width = e - s + 1
                col_slice = bin_crop[:, s:e+1]
                rows_with_fg = np.sum(np.any(col_slice > 0, axis=1))
                frac_rows = rows_with_fg / float(h)
                if width <= LINE_WIDTH_MAX and frac_rows >= LINE_HEIGHT_FRAC:
                    gray_crop[:, s:e+1] = 255
                    removed_positions.append((s, e))
        return gray_crop, removed_positions

    def _init_paddle_ocr(self, det_dir=None, rec_dir=None, device="cpu"):
        if self.ocr_paddle is None:
            print("Initializing PaddleOCR...")
            kw = dict(use_doc_orientation_classify=False,
                      use_doc_unwarping=False,
                      use_textline_orientation=False,
                      device=device)
            if det_dir:
                kw["text_detection_model_dir"] = det_dir
            if rec_dir:
                kw["text_recognition_model_dir"] = rec_dir
            self.ocr_paddle = PaddleOCR(**kw)

    def process_with_paddle(self, img_path):
        """Robust PaddleOCR call that tries common signatures across versions."""
        texts = []

        if not os.path.exists(img_path):
            print(f"[warn] PaddleOCR: image not found {img_path}")
            return []

        # Try ocr without kwargs first (common)
        try:
            raw = self.ocr_paddle.ocr(img_path)
            texts = self._extract_texts_from_ocr_ocr(raw)
            if texts:
                return texts
        except TypeError as e:
            # try alternative signature with cls kw (some builds expect it)
            try:
                raw = self.ocr_paddle.ocr(img_path, cls=False)
                texts = self._extract_texts_from_ocr_ocr(raw)
                if texts:
                    return texts
            except Exception:
                pass
        except Exception:
            # swallow and try other variants
            pass

        # Try ocr with cls=False directly (some versions require explicit kw)
        try:
            raw = self.ocr_paddle.ocr(img_path, cls=False)
            texts = self._extract_texts_from_ocr_ocr(raw)
            if texts:
                return texts
        except Exception:
            pass

        # Fallback: try predict variants (some versions expose predict)
        if hasattr(self.ocr_paddle, "predict"):
            for try_call in (lambda p: self.ocr_paddle.predict(p),
                             lambda p: self.ocr_paddle.predict(input=p)):
                try:
                    pred = try_call(img_path)
                    texts = self._extract_texts_from_predict(pred)
                    if texts:
                        return texts
                except Exception:
                    continue

        print(f"[error] PaddleOCR failed for {img_path}: no usable result")
        return []

    def _extract_texts_from_predict(self, pred):
        texts = []
        if not pred:
            return texts
        if isinstance(pred, list):
            for block in pred:
                if isinstance(block, dict) and "rec_texts" in block:
                    for t in block.get("rec_texts", []):
                        texts.append(str(t))
                else:
                    try:
                        if hasattr(block, "rec_texts"):
                            for t in getattr(block, "rec_texts") or []:
                                texts.append(str(t))
                    except Exception:
                        continue
        return texts

    def _extract_texts_from_ocr_ocr(self, raw):
        texts = []
        if not raw:
            return texts
        # raw typically is list of [ (bbox, (text,score)) ... ] or similar
        if isinstance(raw, list):
            for item in raw:
                try:
                    bbox, rec = item
                    # rec can be [text, score] or (text, score)
                    if isinstance(rec, (list, tuple)) and len(rec) >= 1:
                        text = rec[0]
                        texts.append(str(text))
                    else:
                        texts.append(str(rec))
                except Exception:
                    try:
                        # fallback: maybe item is a tuple of (text,score)
                        if isinstance(item, (list, tuple)) and len(item) >= 1:
                            texts.append(str(item[0]))
                    except Exception:
                        texts.append(str(item))
        else:
            # unexpected format: stringify
            texts.append(str(raw))
        return texts

    # --- Tesseract row segmentation and OCR (unchanged) ---
    def _segment_rows(self, gray_img):
        h, w = gray_img.shape
        darkness = 255 - gray_img.astype(np.int32)
        horiz = np.sum(darkness, axis=1).astype(np.float32)
        if horiz.max() == 0:
            return []
        proj = horiz / horiz.max()
        cand = np.where(proj > H_PROJ_THRESH)[0]
        if cand.size == 0:
            return []
        segments = []
        start = cand[0]
        for i in range(1, len(cand)):
            if cand[i] != cand[i-1] + 1:
                end = cand[i-1]
                segments.append((start, end))
                start = cand[i]
        segments.append((start, cand[-1]))
        rows = []
        for (s, e) in segments:
            hseg = e - s + 1
            if hseg < MIN_ROW_HEIGHT:
                continue
            y0 = max(0, s - MARGIN)
            y1 = min(h - 1, e + MARGIN)
            rows.append((y0, y1))
        if not rows:
            return []
        merged = []
        cur0, cur1 = rows[0]
        for (y0, y1) in rows[1:]:
            if y0 <= cur1 + 2 * MARGIN:
                cur1 = max(cur1, y1)
            else:
                merged.append((cur0, cur1))
                cur0, cur1 = y0, y1
        merged.append((cur0, cur1))
        return merged

    def _binarize_strict(self, gray_crop, thresh=180, adaptive=False, adaptive_block=25, adaptive_C=10):
        if adaptive:
            block = adaptive_block if adaptive_block % 2 == 1 else adaptive_block + 1
            block = max(3, block)
            bin_img = cv2.adaptiveThreshold(gray_crop, 255,
                                          cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                          cv2.THRESH_BINARY, block, adaptive_C)
        else:
            _, bin_img = cv2.threshold(gray_crop, thresh, 255, cv2.THRESH_BINARY)
        return bin_img

    def _clean_text(self, text):
        for pattern, replacement in self.cleaning_patterns:
            text = re.sub(pattern, replacement, text)
        return text.strip()

    def _mongolian_edge_cleanup(self, text, col_idx):
        """Clean leading/trailing junk for Mongolian columns with special cases.

        - Column 5: normalize any trailing 'ком' variants to '/ком/' (compress slashes).
        - Column 7: preserve a trailing 'гээ-2' exactly (do not strip the '-2').
        - Otherwise: remove leading/trailing non-Cyrillic characters.
        """
        if not text:
            return text
        t = text.strip()
        
        old = 'ком'
        maxreplace = 1
        new = ''

        # ---- Column 5 ----
        #this replaces only the last occurence of ком so random words like интерком /ком/ doesn't become интер/ком/ /ком/
        #see reply by Phil B for details https://stackoverflow.com/questions/2556108/rreplace-how-to-replace-the-last-occurrence-of-an-expression-in-a-string
        if col_idx == 5:
            if "ком/" in t:
                new = 'ком/'
            elif "ком /" in t:
                new = 'ком /'
            
            t = ''.join( char for char in t if char not in r'."][)({}\|?:!;”“' )

            while(t and (t[-1].isdigit() or t[-1] == "-" or t[-1] == "/" or t[-1] == ',')):
                t = t[:-1]

            if new != '':
                t = new.join(t.rsplit(old, maxreplace))

            t = t.replace("ком//", "ком/")
            t = t.replace("ком/ /", "ком/")
            t = t.replace("ком //", "ком /")
            t = t.replace("ком / /", "ком /")
            t = t.replace("адиагор", "адиатор")
            t = t.replace("адиагар", "адиатор")
            t = t.replace("адиаор", "адиатор")
            t = t.replace("үрд радиатор", "урд радиатор")
            t = t.replace("ЗЭйркон", "Эйркон")
            t = t.replace("зир", "эйр")
            t = t.replace("кондевишн", "кондейшн")
            t = t.replace("үс ", "ус ")
            t = t.replace(" үс", " ус")
            t = t.replace("жаав", "жааз")
            t = t.replace("эввӨлөрч", "зөөлөвч")
            t = t.replace("Шш", "ш")
            t = t.replace("шШ", "ш")
            t = t.replace("темер", "төмөр")
            t = t.replace("/жааз", "/жааз/")
            t = t.replace("Л, Н", "/I, H/")
            t = t.replace("/Ком", "/Ком/")
            t = t.replace("элэгдэн", "элэгдэл")
            if(t == "үс"):
                t = "ус"
                
        # ---- Column 7 ----
        if col_idx == 7:
            t = ''.join( char for char in t if char not in r'.,"][)({}\|?:!;”“' )
            
            while(t and (t[-1].isdigit() or t[-1] == "-" or t[-1] == "/" or t[-1] == ',')):
                if(t.endswith("-2")):
                    break
                t = t[:-1]

            t = t.replace("Эстимэйг", "Эстимэйт")
            t = t.replace("Эстимзйт", "Эстимэйт")
            t = t.replace("Виннэрвай", "Виннэрвэй")
            t = t.replace("Ассаэт", "Ассэт")
            t = t.replace("Ванью", "Валью")
            t = t.replace("ББанхХас", "БанХас")
            t = t.replace("БанхХас", "БанХас")
            t = t.replace("ББанХас", "БанХас")
            t = t.replace("нзлгээ", "нэлгээ")
            t = t.replace("ЭСТИМЕИТ", "ЭСТИМЕЙТ")
        return t

    def process_with_tesseract(self, img_path, bin_thresh=180, adaptive=False, adaptive_block=25, adaptive_C=10, psm=TESSERACT_PSM):
        if not os.path.exists(img_path):
            raise FileNotFoundError(img_path)
        gray = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise RuntimeError(f"Failed to read image: {img_path}")
        rows = self._segment_rows(gray)
        results = []
        for i, (y0, y1) in enumerate(rows):
            row_px = (y1 - y0 + 1)
            if row_px < MIN_ROW_PX:
                continue
            crop = gray[y0:y1+1, :]
            bin_crop = self._binarize_strict(crop, thresh=bin_thresh, adaptive=adaptive,
                                           adaptive_block=adaptive_block, adaptive_C=adaptive_C)
            fg_pixels = np.sum(bin_crop == 0)
            fg_ratio = fg_pixels / float(bin_crop.size)
            if fg_ratio < MIN_FG_RATIO:
                continue
            config = f"--psm {psm}"
            text = pytesseract.image_to_string(bin_crop, lang=TESS_LANG, config=config)
            text = re.sub(r'[\x00-\x1f\x7f-\x9f]+', '', text).strip()
            text = self._clean_text(text)
            data = pytesseract.image_to_data(bin_crop, lang=TESS_LANG, config=config, output_type=pytesseract.Output.DICT)
            confs = []
            if 'conf' in data:
                for c in data['conf']:
                    try:
                        ci = float(c)
                        if ci >= 0:
                            confs.append(ci)
                    except Exception:
                        continue
            avg_conf = float(np.mean(confs)) if confs else -1.0
            if (not text) and (avg_conf <= 0):
                continue
            results.append(text)
        return results

    def process_spreadsheet(self, input_paths, output_path, det_dir=None, rec_dir=None, device="cpu",
                        bin_thresh=180, adaptive=False, adaptive_block=25, adaptive_C=10, psm=TESSERACT_PSM):
        """
        Process each input image as its own mini-table (equalize rows per-image by padding with a single space ' ')
        then append all image-tables vertically into one final Excel.
        """
        if isinstance(input_paths, str):
            input_paths = [input_paths]
        print(f"Processing spreadsheets: {input_paths}")
        self._init_paddle_ocr(det_dir, rec_dir, device)

        per_image_dfs = []

        for img_idx, input_path in enumerate(input_paths, start=1):
            column_paths = self.extract_columns(input_path)
            if len(column_paths) != 8:
                print(f"Warning: Expected 8 columns, found {len(column_paths)} for {input_path}")

            # collect results for THIS image only
            image_results = {}
            for i in range(1, 9):
                image_results[f'Column_{i}'] = []

            for i, col_path in enumerate(column_paths, 1):
                print(f"Processing column {i} of {input_path}...")
                if i in [5, 7]:
                    results = self.process_with_tesseract(col_path, bin_thresh, adaptive, adaptive_block, adaptive_C, psm)
                    if self.mongolian_clean:
                        results = [self._mongolian_edge_cleanup(r, i) for r in results]
                    image_results[f'Column_{i}'] = results
                else:
                    # Make the paddle call robust; if you previously commented this out, re-enable
                    results = self.process_with_paddle(col_path)
                    results = [self._clean_text(r) for r in results]
                    image_results[f'Column_{i}'] = results

            # Equalize row counts for THIS image (pad shorter columns with a single space ' ')
            counts = {k: len(v) for k, v in image_results.items()}
            max_rows_img = max(counts.values()) if counts else 0

            # If absolutely no rows detected for this image, create one visible blank row so image boundary is visible
            if max_rows_img == 0:
                max_rows_img = 1

            for k, v in image_results.items():
                if len(v) < max_rows_img:
                    v.extend([' '] * (max_rows_img - len(v)))
                    image_results[k] = v

            # Build DataFrame for this image and rename columns to final names
            df_img = pd.DataFrame(image_results)
            ordered_columns = [f'Column_{i}' for i in range(1, 9)]
            df_img = df_img[ordered_columns]

            if len(FINAL_COLUMN_ORDER) == 8:
                rename_map = {f'Column_{i+1}': FINAL_COLUMN_ORDER[i] for i in range(8)}
                df_img = df_img.rename(columns=rename_map)
                df_img = df_img[FINAL_COLUMN_ORDER]

            # Debug summary for this image (helps trace misalignments)
            print(f"[image {img_idx}] per-column counts: {counts}; created df shape: {df_img.shape}")

            per_image_dfs.append(df_img)

            # cleanup only files for this image (don't rmdir temp dir)
            self._cleanup_temp_files(column_paths)

        # Concatenate all per-image dataframes vertically (preserve order)
        if per_image_dfs:
            final_df = pd.concat(per_image_dfs, ignore_index=True, sort=False)
        else:
            # create an empty dataframe with the final columns
            final_df = pd.DataFrame(columns=FINAL_COLUMN_ORDER)

        # Save final dataframe to Excel
        self._create_excel_output(final_df, output_path)
        print(f"Excel file saved to: {output_path}")

    def _create_excel_output(self, df_or_results, output_path):
        """
        Save final output. Accepts either:
        - a pre-built pandas.DataFrame (preferred), or
        - the legacy all_results dict (kept for compatibility).
        """
        # If user passed a DataFrame (new flow), write it directly
        if isinstance(df_or_results, pd.DataFrame):
            df = df_or_results.copy()
        else:
            # Backwards compatibility: df_or_results is the old all_results dict
            all_results = df_or_results
            max_rows = max(len(results) for results in all_results.values()) if all_results else 0
            df_data = {}
            for col_idx in range(1, 9):
                key = f'Column_{col_idx}'
                results = all_results.get(key, [])
                padded_results = results + [' '] * (max_rows - len(results))
                df_data[key] = padded_results
            df = pd.DataFrame(df_data)
            ordered_columns = [f'Column_{i}' for i in range(1, 9)]
            df = df[ordered_columns]
            if len(FINAL_COLUMN_ORDER) == 8:
                rename_map = {f'Column_{i+1}': FINAL_COLUMN_ORDER[i] for i in range(8)}
                df = df.rename(columns=rename_map)
                df = df[FINAL_COLUMN_ORDER]

        # final safety: ensure exact column order exists in output
        for col in FINAL_COLUMN_ORDER:
            if col not in df.columns:
                df[col] = ' '

        df = df[FINAL_COLUMN_ORDER]

        # Write to Excel
        df.to_excel(output_path, index=False, engine='openpyxl')

    def _cleanup_temp_files(self, column_paths):
        for path in column_paths:
            try:
                if os.path.exists(path):
                    os.remove(path)
            except Exception:
                pass
        # do NOT remove the temp directory itself; leave it for subsequent images

# ----------------- helpers for directory input & sorting -----------------
def is_image_file(path):
    return os.path.isfile(path) and os.path.splitext(path)[1].lower() in IMAGE_EXTS

def gather_paths_from_arg(arg):
    if os.path.isdir(arg):
        files = [os.path.join(arg, f) for f in os.listdir(arg) if is_image_file(os.path.join(arg, f))]
        if not files:
            return []
        basenames = [os.path.splitext(os.path.basename(p))[0] for p in files]
        trailing_ints = [re.search(r'(\d+)$', name) for name in basenames]
        if all(m is not None for m in trailing_ints):
            files_sorted = sorted(files, key=lambda p: int(re.search(r'(\d+)$', os.path.splitext(os.path.basename(p))[0]).group(1)))
        else:
            files_sorted = sorted(files, key=lambda p: os.path.getmtime(p))
        return files_sorted
    else:
        if is_image_file(arg):
            return [arg]
        else:
            return []

def expand_input_args(inputs):
    all_paths = []
    for arg in inputs:
        if os.path.isdir(arg) or os.path.isfile(arg):
            all_paths.extend(gather_paths_from_arg(arg))
        else:
            if any(arg.lower().endswith(ext) for ext in IMAGE_EXTS):
                all_paths.append(arg)
    return all_paths

def parse_cleaning_patterns(pattern_strings):
    patterns = []
    for pattern_str in pattern_strings:
        if '→' in pattern_str:
            pattern, replacement = pattern_str.split('→', 1)
        elif '->' in pattern_str:
            pattern, replacement = pattern_str.split('->', 1)
        else:
            pattern = pattern_str
            replacement = ''
        patterns.append((pattern.strip(), replacement.strip()))
    return patterns

def main():
    parser = argparse.ArgumentParser(description="Unified Spreadsheet OCR Pipeline (supports multiple inputs or a directory)")
    parser.add_argument("input", nargs='+', help="Input spreadsheet image path(s) or directory(ies) containing images")
    parser.add_argument("output", help="Output Excel file path")
    parser.add_argument("--temp-dir", default="temp_columns", help="Temporary directory for column images")
    parser.add_argument("--det-model-dir", help="PaddleOCR detection model directory")
    parser.add_argument("--rec-model-dir", help="PaddleOCR recognition model directory")
    parser.add_argument("--device", default="cpu", help="Device for PaddleOCR (cpu/gpu)")
    parser.add_argument("--binarize-thresh", type=int, default=180, help="Binarization threshold for Tesseract")
    parser.add_argument("--adaptive", action="store_true", help="Use adaptive thresholding for Tesseract")
    parser.add_argument("--adaptive-block", type=int, default=25, help="Adaptive block size")
    parser.add_argument("--adaptive-C", type=int, default=10, help="Adaptive constant C")
    parser.add_argument("--psm", type=int, default=TESSERACT_PSM, help="Tesseract PSM mode")
    parser.add_argument("--cleaning-patterns", nargs="*", default=[], help="Custom cleaning patterns in format 'pattern->replacement'")
    parser.add_argument("--mongolian-clean", action="store_true", help="Enable Mongolian leading+trailing-character cleanup for columns 5 and 7")
    args = parser.parse_args()

    if args.cleaning_patterns:
        cleaning_patterns = parse_cleaning_patterns(args.cleaning_patterns)
    else:
        cleaning_patterns = DEFAULT_CLEANING_PATTERNS

    # Expand input args (support directories)
    input_paths = expand_input_args(args.input)
    if not input_paths:
        print("No input images found. Check file paths or directory contents.")
        sys.exit(1)

    print("Final input image sequence:")
    for p in input_paths:
        print("  ", p)

    ocr_processor = SpreadsheetOCR(temp_dir=args.temp_dir, cleaning_patterns=cleaning_patterns,
                                   mongolian_clean=args.mongolian_clean)

    ocr_processor.process_spreadsheet(
        input_paths=input_paths,
        output_path=args.output,
        det_dir=args.det_model_dir,
        rec_dir=args.rec_model_dir,
        device=args.device,
        bin_thresh=args.binarize_thresh,
        adaptive=args.adaptive,
        adaptive_block=args.adaptive_block,
        adaptive_C=args.adaptive_C,
        psm=args.psm
    )

if __name__ == "__main__":
    main()
