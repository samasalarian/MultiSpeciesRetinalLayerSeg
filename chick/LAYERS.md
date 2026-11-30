# Boundary and layer definitions (chick, 11 boundaries)

The model predicts **eleven boundaries**:
- the **ILM**: the inner limiting membrane, the upper surface of the retina (top of RNFL);
- the **lower edge** of each of ten retinal layers, as traced by the expert annotators.

Coordinates are image rows: 0 is the top row of the input and rows increase downward. In every column where they are visible, the boundaries are strictly ordered top to bottom with at least 1 px between neighbours:

`ILM < RNFL < GCL < IPL < INL < OPL < ONL < ELM < EZ < IZ < RPE`

## Boundaries (`boundaries.npy` rows, `boundaries.csv` columns)

| Index | Name | Meaning | Colour in `boundaries_overlay.tif` (RGB) |
|---:|---|---|---|
| 0 | ILM | inner limiting membrane (top of the RNFL) | 255, 255, 255 |
| 1 | RNFL | lower edge of the retinal nerve fibre layer | 255, 0, 0 |
| 2 | GCL | lower edge of the ganglion cell layer | 0, 255, 0 |
| 3 | IPL | lower edge of the inner plexiform layer | 0, 0, 255 |
| 4 | INL | lower edge of the inner nuclear layer | 255, 255, 0 |
| 5 | OPL | lower edge of the outer plexiform layer | 255, 0, 255 |
| 6 | ONL | lower edge of the outer nuclear layer | 0, 255, 255 |
| 7 | ELM | lower edge of the external limiting membrane band | 255, 128, 0 |
| 8 | EZ | lower edge of the ellipsoid zone | 128, 255, 0 |
| 9 | IZ | lower edge of the interdigitation zone | 128, 0, 255 |
| 10 | RPE | lower edge of the retinal pigment epithelium | 255, 0, 192 |

- **ILM source:** the upper edge of the experts' RNFL outline.
- **RPE naming:** the lowest trace is called `PRE` in the original annotation files; it is the same trace.

## Layer regions (`layers_overlay.tif`)

A layer's region is the set of rows strictly below its upper boundary, down to and including its lower boundary. It is filled only in columns where **both** boundaries are visible, and nothing is interpolated across gaps. Nothing above the ILM (the vitreous) and nothing below the RPE lower edge is coloured.

| Layer | Upper limit (exclusive) | Lower limit (inclusive) | Fill colour (RGB) |
|---|---|---|---|
| RNFL | ILM | RNFL | 255, 0, 0 |
| GCL | RNFL | GCL | 0, 255, 0 |
| IPL | GCL | IPL | 0, 0, 255 |
| INL | IPL | INL | 255, 255, 0 |
| OPL | INL | OPL | 255, 0, 255 |
| ONL | OPL | ONL | 0, 255, 255 |
| ELM | ONL | ELM | 255, 128, 0 |
| EZ | ELM | EZ | 128, 255, 0 |
| IZ | EZ | IZ | 128, 0, 255 |
| RPE | IZ | RPE | 255, 0, 192 |

## ILM safety rule and RNFL

RNFL is the only layer bounded by the ILM, so it is the only layer the ILM safety rule affects. In columns where the ILM is flagged unreliable (`data/ilm_reliability.csv`), RNFL is not filled. In a scan whose safety status is `fail`, RNFL is not filled in any column. The predicted boundaries themselves are never moved.

The fills are blended over the image at the opacity set by `--layer-alpha` (default 0.5).
