# Failure analysis: the 20 worst test images of Pipeline C (week 4)

Test set (137 images), final settings (`configs/pipeline_c.json`), run once.
Script: `experiments/failure_analysis.py`. Colours in the figure: green = crack found,
red = crack missed, blue = false alarm (wall marked as crack).

![The 20 worst test images](figures/worst_20.png)

| Rank | Image | IoU | Recall | True area % | Found area % | Main problem |
| ---- | ----- | --- | ------ | ----------- | ------------ | ------------ |
| 1    |       |     |        |             |              |              |
| 2    |       |     |        |             |              |              |
| 3    |       |     |        |             |              |              |
| 4    |       |     |        |             |              |              |
| 5    |       |     |        |             |              |              |
| 6    |       |     |        |             |              |              |
| 7    |       |     |        |             |              |              |
| 8    |       |     |        |             |              |              |
| 9    |       |     |        |             |              |              |
| 10   |       |     |        |             |              |              |
| 11   |       |     |        |             |              |              |
| 12   |       |     |        |             |              |              |
| 13   |       |     |        |             |              |              |
| 14   |       |     |        |             |              |              |
| 15   |       |     |        |             |              |              |
| 16   |       |     |        |             |              |              |
| 17   |       |     |        |             |              |              |
| 18   |       |     |        |             |              |              |
| 19   |       |     |        |             |              |              |
| 20   |       |     |        |             |              |              |

## Kinds of failure

| Kind of failure               | What it looks like in the figure          | Images |
| ----------------------------- | ----------------------------------------- | ------ |
| Thin or faint branches missed | thin red lines next to the green crack    | \_\_\_ |
| Inside of a wide crack missed | red patches in the middle of a wide crack | \_\_\_ |
| False alarms on the wall      | blue spots: stains, holes, dark grain     | \_\_\_ |

## What this means

1. The most common failure is **_ (_** of the 20 images).
2. In \_\_\_ of the 20 images the found area is smaller than the true area, so the pipeline
   misses crack more often than it invents it.
3. Ideas to fix it (not done in this project): \_\_\_
