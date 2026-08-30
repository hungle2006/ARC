# V4 DEEP DSL / Program Library

## Typed values

| Type | Meaning |
|---|---|
| `Grid` | ARC grid |
| `Objects` | tuple of extracted objects |
| `Object` | selected object |
| `Box` | bounding box |
| `Mask` | boolean spatial mask |
| `Int` | count/size-like integer |

The type system prevents invalid programs from being generated.

## Geometry

`Rot90`, `Rot180`, `Rot270`, `FlipH`, `FlipV`, `Transpose`,
`AntiTranspose`.

## Object decomposition

- `ComponentsColor4`
- `ComponentsColor8`
- `ComponentsMulti4`
- `ComponentsMulti8`

## Object selection

- `Largest`, `Smallest`
- `Topmost`, `Bottommost`
- `Leftmost`, `Rightmost`
- `Widest`, `Tallest`
- `Densest`, `Sparsest`
- `UniqueSize`
- `UniqueBBoxShape`
- `UniqueColor`
- `SelectColor[color]`

## Object extraction / crop

- `BBox`
- `ExtractObject`
- `CropObjectFromGrid`
- `CropBox`
- `CropNonZero`
- `CropColor[color]`

## Color

- `InferredRecolor`
- `ReplaceColor[src,dst]`
- `SwapColors[a,b]`
- `NormalizeNonZero[color]`

Color parameters are constrained from demonstrations instead of blindly
enumerating every possible color pair.

## Masks

- `KeepColor[color]`
- `RemoveColor[color]`
- `MaskColor[color]`
- `MaskNonZero`
- `InvertMask`
- `MaskAnd`
- `MaskOr`
- `MaskXor`
- `ApplyMask`
- `PaintMask[color]`

## Composition

- `Overlay`
- `Intersection`
- `Difference`
- `Xor`

## Copy / repetition / pattern

- `ConcatH`
- `ConcatV`
- `RepeatH[n]`
- `RepeatV[n]`
- `CopyTranslate[dr,dc]`
- `TileToOutputShape`

Repeat factors and output shape are inferred from demonstrations.

## Movement

- `Translate[dr,dc]`
- `CopyTranslate[dr,dc]`
- `MoveObjectToLeft`
- `MoveObjectToRight`
- `MoveObjectToTop`
- `MoveObjectToBottom`
- `CenterObject`

Translation parameters are heavily restricted using demonstration evidence.

## Connection

- `ConnectHV`
- `ConnectDiagonal`
- `ExtendHToBoundary`
- `ExtendVToBoundary`

## Symmetry / completion

- `MirrorCompleteH`
- `MirrorCompleteV`
- `MirrorComplete180`

## Morphology / containment

- `FillHoles`
- `OutlineNonZero`
- `Dilate1`
- `Erode1`
- `FillObjectBBox`
- `BorderObjectBBox`

## Counting / construction

- `CountObjects`
- `CountColors`
- `ConstructRow[color]`
- `ConstructCol[color]`
- `ConstructSquare[color]`
- `ConstructDiag[color]`

Example discovered program:

```text
ConstructRow[5](
    CountObjects(
        ComponentsColor4(Input)
    )
)
```

## Macro seeds

V4 includes a small set of high-value program templates such as:

```text
CropObjectFromGrid(Input, Largest(ComponentsColor4(Input)))
ConcatH(Input, FlipH(Input))
ConstructRow[color](CountObjects(ComponentsColor4(Input)))
```

They are not accepted because they are templates. They are executed on every
demonstration and must satisfy the same verification as programs created by
normal enumeration.

## Search hierarchy

| Stage | Default max cost | Beam/type | Max programs | Default time |
|---|---:|---:|---:|---:|
| FAST | 4 | 220 | 12k | 2 s |
| MEDIUM | 7 | 900 | 100k | 10 s |
| DEEP | 10 | 3200 | 450k | 35 s |
| ULTRA | 12 | 6500 | 1.2M | 90 s |

All are configurable.

## Pruning

V4 combines:

- static/task family priors
- typed composition
- inferred parameter restriction
- cost ordering
- partial pixel similarity
- structural similarity
- output-shape bonus
- semantic behavior hashing
- syntactic canonicalization
- family quotas
- family-diverse beams
- runtime/program-count budgets

## Confidence evidence

The engine exposes:

- `num_exact_programs`
- `unique_test_outputs`
- `candidate_agreement`
- `hypothesis_entropy`
- `best_cost`
- `second_best_cost`
- `complexity_margin`
- family priors
- search statistics
- optional LOO accuracy/agreement

These are designed to feed the Meta-Router.
