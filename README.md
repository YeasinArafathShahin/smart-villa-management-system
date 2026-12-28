# smart-villa-management-system
Flutter-based smart villa management system 
## For preview scan this QR code 
<img width="252" height="256" alt="Screenshot 2026-12-29 014913" src="https://github.com/user-attachments/assets/87078a3d-9d8f-49e1-b7b9-c2ef4a0bdcb3" />

## About the ML Models

This project runs two lightweight models trained and exported from Kaggle Notebooks so the Smart Villa system keeps getting smarter over time.

Self-Learning Face Recognition (ml/face_recognition): Built with facenet-pytorch (MTCNN for face detection and InceptionResnetV1 for face embeddings). It enrolls known residents and family members, blocks unknown visitors automatically when similarity drops below the threshold, and saves confident new angles so recognition improves as you use it. Borderline matches pause for quick owner approval. Exports self_learning_face_db.pkl (or face_db.pkl).
Smart Villa NLP Assistant (ml/nlp_assistant): Trains a TF-IDF + LogisticRegression intent classifier on a custom labeled Smart Villa dataset (training_data.json). It figures out what you're asking for, pulls out details like the room and target temperature, and exports villa_nlp_model.joblib. Adding new phrases to the JSON and re-running the notebook makes it better at your phrasing.
