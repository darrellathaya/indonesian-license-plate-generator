// Human-editable config source (mirrors the reference repo's jsonnet).
// Runtime prefers this when the optional `jsonnet` package is installed;
// otherwise it reads the pre-evaluated project_configurations.json.
local PI = 3.14159265359;

// annotation grayscale values: distinct per class, survive erode/dilate.
local digits = { [std.toString(i)]: [16 + i * 8, false] for i in std.range(0, 9) };
local letters = {
  [std.char(65 + i)]: [96 + i * 6, false] for i in std.range(0, 25)
};

{
  "generator_config": {
    "num_out_img": 40,
    "output_directory": "output",
    "img_per_package": 20,
    "apply_misc_noise": true,
    "apply_dirt": true,
    "apply_transform": true,
    "fill_background": true,
  },
  "annotations_config": { "plate": [8, true] } + digits + letters,
  // Template geometry consumed by scripts/make_plates.py. components/plates/*.png
  // was already baked from these exact numbers -- do not change them without
  // re-running make_plates.py (and accepting that every downstream asset shifts).
  "plate_template_config": {
    "width_mm": 430,
    "height_mm": 135,
    "px_per_mm": 2,
    "corner_radius_px": 18,
    "frame_inset_px": 12,
    "frame_width_px": 4,
  },
  "plate_config": {
    // Glyph heights baked by scripts/bake_glyphs.py into components/{numbers,
    // letters,mini_numbers}/*.png -- do not change without re-baking.
    "main_height": 150,
    "mini_height": 44,
    "main_top": 34,
    "mini_top": 196,
    "side_margin": 46,
    "kerning": 10,
    "group_gap": 46,
    "suffix_lengths": [1, 2, 3, 3],
    // Plate-variant sampling weights. NOT YET WIRED IN: asset_manager.get_rnd_plate
    // still does a plain random.choice over the plate names (implicit uniform),
    // matching these weights exactly for now. Wiring weighted sampling in changes
    // the random-call sequence, so it waits for A4; this key documents the target
    // and lets a human override the mix (H5.3) before that lands.
    "variant_weights": { "white": 1, "black": 1, "yellow": 1, "red": 1 },
    // Expiry sampling window, as [min, max] inclusive pairs fed straight into
    // random.randint -- moving the literals here changes nothing about what
    // gets drawn. Currently the full non-plausible range (F7: uniform 00-99,
    // only ~6% plausible); A4 narrows expiry_year_range to a plausible
    // forward window.
    "expiry_month_range": [1, 12],
    "expiry_year_range": [0, 99],
  },
  "noise_config": {
    "misc_probability": 0.4,
    "misc_max": 3,
    "dirt_probability": 0.5,
    // Screw-hole/rivet placement boxes, matching the reference's schema
    // ({y_min,y_max,x_min,x_max} per box). Empty/disabled: plate_generator.py
    // still places misc noise uniformly at random across the whole plate.
    // Reintroducing real bounds here and wiring them into get_rnd_plate is A1.
    "misc_bounds": [],
  },
  "transformations_config": {
    "output_size": [1024, 1024],
    "max_dalpha": PI / 10,
    "max_dbeta": PI / 10,
    "max_dgamma": PI / 10,
    "max_dz": 3.5,
  },
  "components": {
    "plates": "components/plates/*.png",
    "numbers": "components/numbers/*.png",
    "letters": "components/letters/*.png",
    "mini_numbers": "components/mini_numbers/*.png",
    "dirt": "components/dirt/*.png",
    "misc": "components/misc/*.png",
    "backgrounds": "components/backgrounds/*.png",
  },
}
