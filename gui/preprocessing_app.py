from __future__ import annotations

import sys
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from PIL import Image, ImageTk

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from preprocessing.adaptive_preprocessor import process_page
from preprocessing.image_io import import_many, load_rgb, validate_image
from preprocessing.manifest import update_import_manifest
from preprocessing.page_analyzer import analyze_page

RAW_DIR = PROJECT_ROOT / "data" / "custom_writer" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "custom_writer" / "processed"
PREVIEW_DIR = PROCESSED_DIR / "previews"
PREVIEW_MODES = [
    "Original",
    "Deskewed",
    "Normalized",
    "Rule candidates",
    "Detection overlay",
    "Ink protection mask",
    "Removal mask",
    "Cleaned candidate",
]


class InkMorphPreprocessorApp:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("InkMorph | Handwriting Import & Adaptive Preprocessing")
        self.root.geometry("1240x820")
        self.root.minsize(980, 680)

        self.image_paths: list[Path] = []
        self.analysis_cache: dict[str, dict] = {}
        self.preprocessing_cache: dict[str, dict] = {}
        self.preview_photo: ImageTk.PhotoImage | None = None
        self.preview_mode_var = tk.StringVar(value="Original")

        self._configure_style()
        self._build_layout()
        self._set_status("Ready. Import or select handwriting pages to inspect.")
        self._refresh_destination_label()

    def _configure_style(self) -> None:
        style = ttk.Style(self.root)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        style.configure("Header.TLabel", font=("Segoe UI", 17, "bold"))
        style.configure("Subheader.TLabel", font=("Segoe UI", 10, "bold"))
        style.configure("Muted.TLabel", foreground="#666666")
        style.configure("Action.TButton", padding=(10, 6))
        style.configure("Treeview", rowheight=25)

    def _build_layout(self) -> None:
        outer = ttk.Frame(self.root, padding=14)
        outer.pack(fill="both", expand=True)

        header = ttk.Frame(outer)
        header.pack(fill="x", pady=(0, 10))
        ttk.Label(header, text="InkMorph Preprocessor", style="Header.TLabel").pack(anchor="w")
        ttk.Label(
            header,
            text="Stage 2.3 — Local rule-colour and ink-protection previews (originals remain untouched)",
            style="Muted.TLabel",
        ).pack(anchor="w", pady=(3, 0))

        main = ttk.Panedwindow(outer, orient="horizontal")
        main.pack(fill="both", expand=True)

        left = ttk.Frame(main, padding=(0, 0, 10, 0))
        right = ttk.Frame(main, padding=(10, 0, 0, 0))
        main.add(left, weight=1)
        main.add(right, weight=3)

        ttk.Label(left, text="Selected pages", style="Subheader.TLabel").pack(anchor="w", pady=(0, 6))
        list_frame = ttk.Frame(left)
        list_frame.pack(fill="both", expand=True)
        self.page_list = tk.Listbox(
            list_frame,
            selectmode=tk.EXTENDED,
            activestyle="dotbox",
            font=("Segoe UI", 9),
            exportselection=False,
        )
        scrollbar = ttk.Scrollbar(list_frame, orient="vertical", command=self.page_list.yview)
        self.page_list.configure(yscrollcommand=scrollbar.set)
        self.page_list.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")
        self.page_list.bind("<<ListboxSelect>>", self._on_selection_change)

        ttk.Button(left, text="Add page images…", command=self.add_images, style="Action.TButton").pack(fill="x", pady=(9, 4))
        ttk.Button(left, text="Load images already in raw/", command=self.load_raw_images).pack(fill="x", pady=3)
        ttk.Button(left, text="Remove selected", command=self.remove_selected).pack(fill="x", pady=3)
        ttk.Button(left, text="Clear list", command=self.clear_list).pack(fill="x", pady=3)

        ttk.Separator(left).pack(fill="x", pady=10)
        ttk.Label(left, text="Original import destination", style="Subheader.TLabel").pack(anchor="w")
        self.destination_label = ttk.Label(left, text="", style="Muted.TLabel", wraplength=280, justify="left")
        self.destination_label.pack(anchor="w", fill="x", pady=(5, 8))
        ttk.Button(left, text="Import selected pages to raw/", command=self.import_selected, style="Action.TButton").pack(fill="x", pady=3)

        ttk.Separator(left).pack(fill="x", pady=10)
        ttk.Label(left, text="Page analysis", style="Subheader.TLabel").pack(anchor="w")
        ttk.Button(left, text="Analyze selected page", command=self.analyze_selected).pack(fill="x", pady=(5, 3))
        ttk.Button(left, text="Analyze all listed pages", command=self.analyze_all).pack(fill="x", pady=3)
        ttk.Button(
            left,
            text="Build adaptive preview (selected)",
            command=self.build_preview_selected,
            style="Action.TButton",
        ).pack(fill="x", pady=(8, 3))
        ttk.Button(left, text="Build previews for all pages", command=self.build_preview_all).pack(fill="x", pady=3)

        preview_header = ttk.Frame(right)
        preview_header.pack(fill="x", pady=(0, 6))
        ttk.Label(preview_header, text="Page / preprocessing preview", style="Subheader.TLabel").pack(side="left")
        self.preview_mode = ttk.Combobox(
            preview_header,
            textvariable=self.preview_mode_var,
            values=PREVIEW_MODES,
            state="readonly",
            width=24,
        )
        self.preview_mode.pack(side="right")
        self.preview_mode.bind("<<ComboboxSelected>>", self._on_preview_mode_change)

        self.preview_frame = ttk.Frame(right, relief="solid", borderwidth=1)
        self.preview_frame.pack(fill="both", expand=True)
        self.preview_label = ttk.Label(
            self.preview_frame,
            text="No page selected\n\nUse ‘Add page images…’ to choose handwriting pages.",
            anchor="center",
            justify="center",
            style="Muted.TLabel",
        )
        self.preview_label.pack(fill="both", expand=True, padx=8, pady=8)

        info_header = ttk.Frame(right)
        info_header.pack(fill="x", pady=(10, 5))
        ttk.Label(info_header, text="Diagnostics", style="Subheader.TLabel").pack(side="left")
        ttk.Label(info_header, text="Candidate cleanup is for review only", style="Muted.TLabel").pack(side="right")
        self.info_text = tk.Text(right, height=10, wrap="word", font=("Consolas", 9), state="disabled")
        self.info_text.pack(fill="x")

        footer = ttk.Frame(outer)
        footer.pack(fill="x", pady=(10, 0))
        self.status_label = ttk.Label(footer, text="", style="Muted.TLabel")
        self.status_label.pack(side="left", fill="x", expand=True)
        ttk.Label(footer, text="InkMorph", style="Muted.TLabel").pack(side="right")

    def _refresh_destination_label(self) -> None:
        self.destination_label.configure(text=str(RAW_DIR))

    def _set_status(self, message: str) -> None:
        self.status_label.configure(text=message)
        self.root.update_idletasks()

    def _selected_indices(self) -> list[int]:
        return list(self.page_list.curselection())

    def _selected_paths(self) -> list[Path]:
        return [self.image_paths[i] for i in self._selected_indices()]

    def add_images(self) -> None:
        filetypes = [("Image files", "*.png *.jpg *.jpeg *.bmp *.tif *.tiff"), ("All files", "*.*")]
        selected = filedialog.askopenfilenames(parent=self.root, title="Select handwriting page images", filetypes=filetypes)
        if not selected:
            return
        added = 0
        skipped = 0
        for item in selected:
            path = Path(item).expanduser().resolve()
            if path in self.image_paths:
                skipped += 1
                continue
            valid, reason = validate_image(path)
            if not valid:
                messagebox.showwarning("Unsupported or invalid image", f"{path.name}\n\n{reason}", parent=self.root)
                continue
            self.image_paths.append(path)
            self.page_list.insert(tk.END, path.name)
            added += 1
        if self.image_paths and not self.page_list.curselection():
            self.page_list.selection_set(0)
            self.page_list.activate(0)
            self._show_current_preview()
        self._set_status(f"Added {added} image(s)." + (f" Skipped {skipped} duplicate selection(s)." if skipped else ""))

    def load_raw_images(self) -> None:
        RAW_DIR.mkdir(parents=True, exist_ok=True)
        paths = sorted(p.resolve() for p in RAW_DIR.iterdir() if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"})
        added = 0
        for path in paths:
            if path not in self.image_paths:
                valid, _ = validate_image(path)
                if valid:
                    self.image_paths.append(path)
                    self.page_list.insert(tk.END, path.name)
                    added += 1
        if self.image_paths and not self.page_list.curselection():
            self.page_list.selection_set(0)
            self.page_list.activate(0)
            self._show_current_preview()
        self._set_status(f"Loaded {added} new image(s) from raw/. Total listed: {len(self.image_paths)}.")

    def remove_selected(self) -> None:
        indices = self._selected_indices()
        if not indices:
            return
        for index in reversed(indices):
            path = self.image_paths.pop(index)
            self.analysis_cache.pop(str(path), None)
            self.preprocessing_cache.pop(str(path), None)
            self.page_list.delete(index)
        self._clear_preview("Select another page to preview.")
        self._clear_analysis()
        self._set_status(f"Removed {len(indices)} page(s) from the selection list. Source files were not changed.")

    def clear_list(self) -> None:
        self.image_paths.clear()
        self.analysis_cache.clear()
        self.preprocessing_cache.clear()
        self.page_list.delete(0, tk.END)
        self._clear_preview("No page selected.")
        self._clear_analysis()
        self._set_status("Selection list cleared. No source files were changed.")

    def _on_selection_change(self, _event=None) -> None:
        if self._selected_paths():
            self._show_current_preview()
            path = self._selected_paths()[0]
            result = self.preprocessing_cache.get(str(path))
            if result:
                self._display_preprocessing(result["diagnostics"])
            elif str(path) in self.analysis_cache:
                self._display_analysis(self.analysis_cache[str(path)])
            else:
                self._clear_analysis()

    def _on_preview_mode_change(self, _event=None) -> None:
        self._show_current_preview()

    def _show_current_preview(self) -> None:
        paths = self._selected_paths()
        if paths:
            self._show_preview(paths[0], self.preview_mode_var.get())

    def _show_preview(self, source_path: Path, mode: str = "Original") -> None:
        try:
            result = self.preprocessing_cache.get(str(source_path))
            preview_path = source_path
            if mode != "Original" and result:
                preview_path = result["output_paths"].get(mode, source_path)
            with Image.open(preview_path) as image:
                preview = image.convert("RGB")
                preview.thumbnail((900, 500))
                self.preview_photo = ImageTk.PhotoImage(preview)
            self.preview_label.configure(image=self.preview_photo, text="")
        except Exception as exc:
            self.preview_photo = None
            self.preview_label.configure(image="", text=f"Could not preview {source_path.name}\n{exc}")

    def _clear_preview(self, message: str) -> None:
        self.preview_photo = None
        self.preview_label.configure(image="", text=message)

    def _write_info(self, content: str) -> None:
        self.info_text.configure(state="normal")
        self.info_text.delete("1.0", tk.END)
        self.info_text.insert("1.0", content)
        self.info_text.configure(state="disabled")

    def _clear_analysis(self) -> None:
        self._write_info("No analysis available. Select a page and run analysis or build an adaptive preview.")

    def _display_analysis(self, result: dict) -> None:
        lines = [
            f"File:              {result['filename']}",
            f"Dimensions:        {result['width_px']} × {result['height_px']} px ({result['orientation_hint']})",
            f"Brightness:        mean {result['brightness_mean_0_255']:.1f} / median {result['brightness_median_0_255']:.1f}",
            f"Contrast (std):    {result['contrast_std_0_255']:.1f}",
            f"Mean saturation:   {result['mean_saturation_0_255']:.1f} / 255",
            f"Blue/cyan pixels:  {result['blue_cyan_pixel_percent']:.4f}% ({result['blue_cyan_pixel_count']:,} pixels)",
            f"Red/magenta:       {result['red_magenta_pixel_percent']:.4f}% ({result['red_magenta_pixel_count']:,} pixels)",
            f"Green pixels:      {result['green_pixel_percent']:.4f}% ({result['green_pixel_count']:,} pixels)",
            f"Horizontal clues:  {result['horizontal_structure_percent_of_foreground']:.3f}% of thresholded foreground",
            f"Vertical clues:    {result['vertical_structure_percent_of_foreground']:.3f}% of thresholded foreground",
            "",
            result["analysis_note"],
            "No cleanup has been applied.",
        ]
        self._write_info("\n".join(lines))

    def _display_preprocessing(self, result: dict) -> None:
        removal = result["removal_assessment"]
        lines = [
            f"File:                    {result['filename']}",
            f"Dimensions:              {result['original_width_px']} × {result['original_height_px']} px",
            f"Estimated skew:           {result['estimated_skew_degrees']:.3f}° ({result['skew_line_segments']} long segments)",
            f"Applied deskew:           {result['applied_deskew_degrees']:.3f}°",
            f"Horizontal components:    {result['horizontal_rule_components']}",
            f"Vertical components:      {result['vertical_rule_components']}",
            f"Rule candidate coverage:  {result['rule_candidate_percent_of_page']:.3f}%",
            f"Ink protection coverage:   {result['ink_protection_percent_of_page']:.3f}%",
            f"Removal preview coverage: {result['conservative_removal_percent_of_page']:.3f}%",
            f"Removal confidence:       {removal['confidence'].upper()}",
            f"Threshold method:         {removal.get('threshold_method', 'n/a')}",
            f"Median dark threshold:    {removal.get('dark_threshold_median', 'n/a')}",
            f"Protection fraction:      {removal.get('protection_fraction_of_candidates', 'n/a')}",
            f"Rule rows processed:      {removal.get('horizontal_rows_processed', 'n/a')}",
            f"Rule columns processed:   {removal.get('vertical_columns_processed', 'n/a')}",
            f"Dark pixels protected:    {removal.get('horizontal_protection', {}).get('dark_protected_pixels', 0) + removal.get('vertical_protection', {}).get('dark_protected_pixels', 0)}",
            f"Color outliers protected: {removal.get('horizontal_protection', {}).get('color_protected_pixels', 0) + removal.get('vertical_protection', {}).get('color_protected_pixels', 0)}",
            f"Color preserved:          {result.get('cleaned_candidate_preserves_color', False)}",
            "",
            f"Assessment: {removal['reason']}",
            "",
            result["warning"],
            f"Saved previews: {result.get('output_dir', '')}",
        ]
        self._write_info("\n".join(lines))

    def analyze_selected(self) -> None:
        paths = self._selected_paths()
        if not paths:
            messagebox.showinfo("Select a page", "Choose a page in the list first.", parent=self.root)
            return
        path = paths[0]
        try:
            self._set_status(f"Analyzing {path.name}…")
            result = analyze_page(path)
            self.analysis_cache[str(path)] = result
            self._display_analysis(result)
            self._save_manifest([], [result])
            self._set_status(f"Analysis complete: {path.name}. Original pixels were not modified.")
        except Exception as exc:
            messagebox.showerror("Analysis failed", f"{path.name}\n\n{exc}", parent=self.root)
            self._set_status("Analysis failed. See the error message.")

    def analyze_all(self) -> None:
        if not self.image_paths:
            messagebox.showinfo("No pages", "Add page images first.", parent=self.root)
            return
        results, failures = [], []
        for index, path in enumerate(self.image_paths, start=1):
            self._set_status(f"Analyzing page {index}/{len(self.image_paths)}: {path.name}")
            try:
                result = analyze_page(path)
                self.analysis_cache[str(path)] = result
                results.append(result)
            except Exception as exc:
                failures.append(f"{path.name}: {exc}")
        self._save_manifest([], results)
        selected = self._selected_paths()
        chosen = selected[0] if selected else self.image_paths[0]
        if str(chosen) in self.analysis_cache:
            self._display_analysis(self.analysis_cache[str(chosen)])
        summary = f"Analyzed {len(results)} page(s)."
        if failures:
            summary += "\n\nCould not analyze:\n" + "\n".join(failures[:10])
        messagebox.showinfo("Analysis finished", summary, parent=self.root)
        self._set_status(summary.replace("\n", " "))

    def build_preview_selected(self) -> None:
        paths = self._selected_paths()
        if not paths:
            messagebox.showinfo("Select a page", "Choose one page in the list first.", parent=self.root)
            return
        path = paths[0]
        try:
            self._set_status(f"Building adaptive preview for {path.name}…")
            result = process_page(path, PREVIEW_DIR)
            self.preprocessing_cache[str(path)] = result
            self.preview_mode_var.set("Detection overlay")
            self._show_preview(path, "Detection overlay")
            self._display_preprocessing(result["diagnostics"])
            self._set_status(f"Preview built for {path.name}. Original image remains unchanged.")
        except Exception as exc:
            messagebox.showerror("Preprocessing preview failed", f"{path.name}\n\n{exc}", parent=self.root)
            self._set_status("Preview generation failed. See the error message.")

    def build_preview_all(self) -> None:
        if not self.image_paths:
            messagebox.showinfo("No pages", "Add or load page images first.", parent=self.root)
            return
        failures = []
        completed = 0
        for index, path in enumerate(self.image_paths, start=1):
            self._set_status(f"Building preview {index}/{len(self.image_paths)}: {path.name}")
            try:
                self.preprocessing_cache[str(path)] = process_page(path, PREVIEW_DIR)
                completed += 1
            except Exception as exc:
                failures.append(f"{path.name}: {exc}")
        selected = self._selected_paths()
        chosen = selected[0] if selected else self.image_paths[0]
        if str(chosen) in self.preprocessing_cache:
            self.preview_mode_var.set("Detection overlay")
            self._show_preview(chosen, "Detection overlay")
            self._display_preprocessing(self.preprocessing_cache[str(chosen)]["diagnostics"])
        message = f"Built previews for {completed} page(s)."
        if failures:
            message += "\n\nFailures:\n" + "\n".join(failures[:10])
        messagebox.showinfo("Preview generation finished", message, parent=self.root)
        self._set_status(message.replace("\n", " "))

    def import_selected(self) -> None:
        paths = self._selected_paths()
        if not paths:
            messagebox.showinfo("Select pages", "Select one or more pages to import.", parent=self.root)
            return
        records, errors = import_many(paths, RAW_DIR)
        self._save_manifest(
            [record.to_dict() for record in records],
            [self.analysis_cache[str(path)] for path in paths if str(path) in self.analysis_cache],
        )
        imported = sum(record.status == "imported" for record in records)
        already = sum(record.status == "already_imported" for record in records)
        message = f"Imported: {imported}\nAlready present: {already}\nFailed: {len(errors)}\n\nSaved originals in:\n{RAW_DIR}"
        if errors:
            message += "\n\nErrors:\n" + "\n".join(f"{path.name}: {reason}" for path, reason in errors[:10])
        messagebox.showinfo("Import complete", message, parent=self.root)
        self._set_status(f"Import complete: {imported} new, {already} already present, {len(errors)} failed.")

    def _save_manifest(self, records: list[dict], analyses: list[dict]) -> None:
        try:
            update_import_manifest(PROCESSED_DIR, records, analyses)
        except Exception as exc:
            messagebox.showwarning("Manifest warning", f"Could not update import metadata:\n{exc}", parent=self.root)


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    root = tk.Tk()
    InkMorphPreprocessorApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
