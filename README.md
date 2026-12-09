# Cranium Landmark Detection & Segmentation in Ultrasound

Two deep-learning tasks on cranium ultrasound images, aimed at making biometric measurements consistent and less dependent on manual annotation.

**Walk-through:** a short captioned tour of this case study ([full video](assets/walkthrough.mp4)).

![Walk-through](assets/walkthrough.gif)

| Task | Goal | Model |
|---|---|---|
| **A. Landmark detection** | Locate the biometry points on each image | CNN regressor (PyTorch), 224×224 grayscale input |
| **B. Cranium segmentation** | Delineate the cranium boundary (the ellipse used for head measurements) | DUCKNet and U-Net, 256×256 input |

## Key finding

The landmark model initially did not learn. Tracing it back showed the **ground-truth coordinates did not line up with the resized images**. `New_Ground_Truth_creation.ipynb` rebuilds the labels in the resized coordinate frame; after that fix, validation loss fell steadily (to ~498 at epoch 33, in pixel² units). Checking labels before tuning the model was the main lesson.

Segmentation (U-Net/DUCKNet) reached a validation loss of ~0.025 after 25 epochs.

## Structure

```
New_Ground_Truth_creation.ipynb   # label repair for Task A
Task_1_landmark/Task_1_Landmark.ipynb   # training
Task_1_landmark/Task_1_Test.ipynb       # load weights, predict, draw points
Task_2_Segmentation/Task_segmentation.ipynb   # DUCKNet + U-Net training
Task_2_Segmentation/Task_2_Testing.ipynb      # inference and mask visualisation
Report.pdf                         # method and results write-up
```

## Data

The ultrasound images were provided for a technical assessment and are not redistributed here.

## Next steps

- Report mean radial error (mm or px) for landmarks and Dice / IoU for segmentation, rather than loss only.
- Add 2–3 prediction overlays to this README.
