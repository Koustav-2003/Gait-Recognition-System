# GaitBase Video Demo

Experimental gait-embedding comparison using a fine-tuned GaitBase model and YOLO26 segmentation. The included checkpoint is the epoch-12 model supplied for this project. Inference samples 24 frames, as in the validation experiment.

## Run locally

Install PyTorch and torchvision for your device, then run:

```powershell
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

On the first run, Ultralytics downloads `yolo26n-seg.pt`. Upload a short video with one person walking and consent to processing. Register a name, then compare another video. No retraining is required when adding a person to the gallery.

Gallery entries are held in the current Streamlit session, not in a database. Temporary video files are removed after processing, though an abrupt crash may leave a file behind. Clear the gallery when finished. The app always shows the closest entry; there is no calibrated unknown-person threshold for real videos. Similarities are not probabilities, and this demo is not suitable for identification, access control or surveillance.

The model was evaluated on CASIA-B silhouettes using a simplified protocol. This does not establish real-world accuracy for YOLO-generated masks. The app and 24-frame inference have not been validated on actual walking videos. This local demo does not provide authentication and is not ready for public deployment. Hosting CPU and memory limits need testing.

## Credits and licences

The GaitBase architecture is adapted from [OpenGait](https://github.com/ShiqiYu/OpenGait). YOLO26 segmentation is provided by [Ultralytics](https://docs.ultralytics.com/tasks/segment/), which offers AGPL-3.0 and Enterprise licensing. Check the applicable licences for the project and model weights before distributing or deploying them.
