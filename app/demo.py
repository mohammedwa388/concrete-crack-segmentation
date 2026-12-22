"""Demo application: run the final pipeline (Pipeline C) on any concrete photo.

Usage, from the project folder:
    python app/demo.py                         opens a window to choose a photo
    python app/demo.py photo.jpg               runs on that photo
    python app/demo.py photo.jpg mask.jpg      also shows the errors against the true mask
                                               (use it to show a failure case)
The window shows every stage of the pipeline, the crack measurements and the decision.
The same picture is saved to outputs/<name>_demo.png.
"""

import sys
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import metrics
import morphology
import pipeline
import run_pipeline
import segmentation

ROOT = Path(__file__).resolve().parents[1]


def choose_file(title):
    """Open a file window and return the chosen path (or None)."""
    import tkinter
    from tkinter import filedialog
    window = tkinter.Tk()
    window.withdraw()
    path = filedialog.askopenfilename(title=title,
                                      filetypes=[("Images", "*.jpg *.jpeg *.png *.JPG")])
    window.destroy()
    return path or None


def stages(image, config):
    """Run Pipeline C and keep the picture after every stage."""
    enhanced = pipeline.enhance_image(image, config["enhance"])
    smoothed = pipeline.smooth_image(enhanced, config["smooth"], config["smooth_size"],
                                     config["d0"])
    thresholded = segmentation.adaptive_threshold(smoothed, config["block_size"], config["c"])
    cleaned = pipeline.clean_mask(thresholded, config["se_shape"], config["se_size"],
                                  config["min_area"])
    return [enhanced, smoothed, thresholded, cleaned]


def overlay(image, mask, truth=None):
    """Crack drawn on the photo. With the true mask: green found, red missed, blue false."""
    picture = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    if truth is None:
        picture[mask == 1] = [255, 0, 0]
        x1, y1, x2, y2 = morphology.measure(mask)["box"] or (0, 0, 0, 0)
        cv2.rectangle(picture, (x1, y1), (x2, y2), (255, 255, 0), 2)
        return picture
    picture[(mask == 1) & (truth == 1)] = [0, 200, 0]
    picture[(mask == 0) & (truth == 1)] = [255, 0, 0]
    picture[(mask == 1) & (truth == 0)] = [0, 120, 255]
    return picture


def main():
    photo = sys.argv[1] if len(sys.argv) > 1 else choose_file("Choose a concrete photo")
    if photo is None:
        print("No photo chosen")
        return
    truth = None
    if len(sys.argv) > 2:
        truth = run_pipeline.load_image(sys.argv[2])
        truth = (truth > 127).astype(np.uint8)

    config = run_pipeline.load_config()
    image = run_pipeline.load_image(photo)
    enhanced, smoothed, thresholded, mask = stages(image, config)
    result = morphology.measure(mask)
    decision = morphology.decide(result["area_percent"])

    text = (f"crack pieces: {result['pieces']}   crack area: "
            f"{result['area_percent']:.2f} %   box: {result['box']}   decision: {decision}")
    if truth is not None:
        text += (f"\nagainst the true mask:  IoU {metrics.iou(mask, truth):.3f}   recall "
                 f"{metrics.recall(mask, truth):.3f}   (green found, red missed, blue false)")
    print(Path(photo).name)
    print(text)

    pictures = [image, enhanced, smoothed, thresholded, mask, overlay(image, mask, truth)]
    titles = ["photo", "1 enhancement (stretch)", "2 noise removal (Gaussian low-pass)",
              "3 adaptive threshold", "4 clean-up (morphology)", decision.upper()]
    figure = plt.figure(figsize=(15, 8.5))
    figure.suptitle("Concrete crack segmentation - " + Path(photo).name + "\n" + text,
                    fontsize=11)
    for i in range(6):
        plt.subplot(2, 3, i + 1)
        if i == 5:
            plt.imshow(pictures[i])
        else:
            plt.imshow(pictures[i], cmap="gray")
        plt.title(titles[i], color="red" if i == 5 and decision != "no action" else "black")
        plt.axis("off")
    plt.tight_layout()
    run_pipeline.OUTPUTS.mkdir(exist_ok=True)
    path = run_pipeline.OUTPUTS / (Path(photo).stem + "_demo.png")
    plt.savefig(path, dpi=80)
    print("Saved", path.relative_to(ROOT))
    plt.show()


if __name__ == "__main__":
    main()
