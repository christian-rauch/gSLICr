# Test images

The images are in the public domain and were taken from [scikit-image](https://github.com/scikit-image/scikit-image/tree/v0.25.2/skimage/data) v0.25.2.

| Image | Size | Source |
|---|---|---|
| `chelsea.png` | 451x300 | Chelsea the cat, CC0 by Stefan van der Walt, without colour profile |
| `coffee.png` | 600x400 | Coffee cup, CC0 by Rachel Michetti |
| `rocket.png` | 640x427 | Launch of DSCOVR on Falcon 9, released into the public domain by [SpaceX](https://www.flickr.com/photos/spacexphotos/16511594820/), converted from JPEG |

`reference_<image>_<configuration>.png` are the labels of the CPU implementation. The image `sample` is `sample.bmp` in the root directory. Run `test_cpu` with `GSLICR_UPDATE_REFERENCE=1` to regenerate them.
