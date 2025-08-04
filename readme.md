#  Real-Time Speaker Identification with Unknown Detection

This project performs **real-time speaker identification from microphone audio**, using:
-  **SpeechBrain ECAPA-TDNN** embeddings
- A **trained SVM classifier** for speaker prediction
- **Open-set detection** to handle **unknown speakers**

---

##  Features

-  Live audio input from your microphone
-  Speaker embedding extraction using `speechbrain`
-  Identification of known speakers using a trained `SVM`
-  Flagging of unknown speakers using a confidence threshold

---

##  Requirements

Install dependencies with:

```bash
pip install -r requirements.txt
```

## Making Real-Time Detections from Audio Streams

- First extract embeddings from your audio clips using 
```bash
python extract_embeddings.py
```
 > NOTE -> Make sure that you create a `data/` folder and within it keep audio clips of each speaker separately in a folder of speaker's name `speaker1/`,`speaker2/`,etc.

- Next, train the SVM Classifier that will take your embeddings and labels from the folder name of your speaker and save the trained SVM model to `.pkl` model.

- In, order to perform real-time detection, you need to load the saved `.pkl` model of SVM classifier and then run
```bash
python real_time_speaker_identification.py
```