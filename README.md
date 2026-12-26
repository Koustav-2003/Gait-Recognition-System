# Gait Recognition System

An experimental gait recognition demo that uses **YOLO26** to extract person silhouettes from walking videos and a fine-tuned **GaitBase** model to compare walking patterns.

## Live Demo

[Try the Gait Recognition App](https://gait-recognition-koustav.streamlit.app/)

## How It Works

1. Register a person by uploading a walking video.
2. YOLO26 detects the person and extracts silhouettes from the video.
3. GaitBase processes 24 silhouette frames and creates a gait embedding.
4. Upload another walking video to compare its embedding with the session gallery.
5. The app displays the closest registered entry and its cosine similarity score.

Adding a person to the gallery does not require retraining.

## Model and Evaluation

The GaitBase model was fine-tuned using **CASIA-B** silhouette sequences. The selected checkpoint is from epoch 12.

| Split | Overall Rank-1 | Normal | Bag | Coat |
|---|---:|---:|---:|---:|
| Validation | 76.00% | 84.00% | 81.33% | 62.67% |
| Test | 70.67% | 78.67% | 78.67% | 54.67% |

These results use a simplified evaluation protocol with 24 frames. They are not directly comparable to official CASIA-B benchmark results and do not establish accuracy on real videos processed by YOLO26.

## Tech Stack

- **Gait model:** GaitBase
- **Person segmentation:** YOLO26
- **Deep learning:** PyTorch
- **Video processing:** OpenCV
- **Interface and hosting:** Streamlit and Streamlit Community Cloud

## Run Locally

Clone the repository:

```bash
git clone https://github.com/Koustav-2003/Gait-Recognition-System.git
cd Gait-Recognition-System
```

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

Start the app:

```bash
python -m streamlit run app.py
```

On first use, Ultralytics downloads the YOLO26 segmentation weights.

## Limitations

- The app always returns the closest gallery entry, even if the person is not registered. It does not have a calibrated unknown-person threshold.
- Similarity scores are **not probabilities**.
- Gallery entries are stored only for the current Streamlit session.
- Uploaded videos are written temporarily for processing and normally removed afterwards; an abrupt crash may leave temporary files behind.
- Obtain consent before processing someone’s video.
- This is a research and learning demo, not a reliable identity or security system.

## Credits

- GaitBase architecture adapted from [OpenGait](https://github.com/ShiqiYu/OpenGait).
- Person segmentation provided by [Ultralytics YOLO26](https://docs.ultralytics.com/tasks/segment/).

Review the applicable OpenGait, model-weight, dataset and Ultralytics licences before distributing or deploying the project.