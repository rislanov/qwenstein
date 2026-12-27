# Reconstructing a missing row in a tiled image

An imaging instrument sends a photograph as a stream of rectangular tiles. Each tile is independent except for a thin border used by the reconstruction filter. The receiver stores the tiles in a directory and builds a preview as soon as it has enough data for the first horizontal strip. An operator can request a larger view of any region while the remaining tiles are still arriving.

One morning the preview showed a pale line across a dark roof. The full image contained no such line. The operator saved the incoming stream and the order in which the preview requests had arrived. Replaying the same stream slowly produced a clear image. Replaying the saved requests at their original times reproduced the pale line.

## Coordinate systems

Number the columns of pixels from zero on the left. Number the rows from zero at the top. A tile covers the rectangle with horizontal coordinates in the interval [x, x + w) and vertical coordinates in the interval [y, y + h). Its border extends two pixels beyond each edge when those pixels exist. The last column of tiles may be narrower than the others.

For a photograph 2,050 pixels wide with a nominal tile width of 256, the first eight tiles cover 2,048 columns. The ninth contains two original columns. The input buffer for the ninth tile has four columns when the left border is present. The row stride in bytes may be larger than four times the number of bytes per pixel because the sender aligns the beginning of every row to a multiple of sixteen bytes.

| Tile column | First original pixel | Last original pixel | Left border | Right border |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 0 | 255 | 0 | 2 |
| 1 | 256 | 511 | 2 | 2 |
| 7 | 1792 | 2047 | 2 | 2 |
| 8 | 2048 | 2049 | 2 | 0 |

The receiver first checks the dimensions against the image header. It then calculates the range of bytes occupied by each row. The final row needs only the bytes that contain actual pixels. Requiring a full stride after the last row would reject a valid tightly terminated buffer. A separate check verifies that the stride is large enough to prevent adjacent rows from overlapping.

## A preview is a measurement of available data

Suppose the vertical filter uses five rows of input to produce one row of output. The last two rows of a strip depend on the next strip. When that strip is late, the preview can either wait for it or use a temporary extension of the last available row. The extension gives the operator a useful image quickly. It also creates an obligation to revisit the affected rows after the missing strip arrives.

Mark each provisional rectangle with the identifiers of the tiles that would make it complete. When a tile is published, remove its identifier from each dependent rectangle. If the list becomes empty, schedule a fresh reconstruction. A worker takes a snapshot of the tile versions before starting. At publication time it compares those versions with the ones currently registered for the rectangle.

The pale line appeared when the first worker finished after the second worker had already published the complete result. Both workers wrote to the same preview buffer. A check at the start of the computation allowed the first worker to continue because its input was current at that instant. A second check immediately before publication prevents a provisional result from replacing a complete one.

## Testing the repair

Construct an image with a constant background and a dark diagonal stripe crossing every tile boundary. Use exact integer samples for the source image. Build a reference preview by running the filter on the complete photograph without tiling. For the streaming test, withhold one strip, request a preview and suspend the worker after it reads its final input row. Deliver the missing strip and let a second worker publish the complete rectangle. Finally release the suspended worker.

Compare the two previews at every pixel. If the filter rounds intermediate values differently at a tile edge, count the affected pixels and record the largest absolute difference for each channel. For an integer filter with identical rounding rules the two images should agree exactly. Save a small crop centred on the first differing pixel to make any new discrepancy easy to inspect.

Repeat the test with a one-pixel image, an image exactly one tile wide and an image whose last tile has only one row. Include a case in which the very last strip arrives first. In each run count the provisional rectangles that remain after delivery of the final tile. The count should reach zero even when the user closes the preview window before the last worker completes.

The full photograph uses the same published source tiles but has its own destination buffer. A slow preview must never hold a lock on that buffer while the operator waits for the original image. Record the duration of the longest publication step and the maximum number of borrowed source tiles so that a later change in the filter can be evaluated under the same delivery schedule.
