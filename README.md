# Villa Sense: IoT-Based Smart Villa Management System

**An Undergraduate Thesis Project by Yeasin Arafath**

Villa Sense is an undergraduate thesis project developed as part of the Bachelor of Science in Computer Science and Engineering programme at **Bandarban University, Bangladesh**.

The project explores the design of an intelligent villa management system that brings together smart-home device control, environmental monitoring, home security, and machine-learning-based assistance within a unified application.

The main goal is to provide a centralized platform through which residents can monitor and manage different aspects of a smart villa, while exploring how machine learning can support more convenient and intelligent home management.

---

## Project Overview

Managing multiple devices and household systems independently can make smart-home management complicated. Villa Sense explores an integrated approach in which different villa functions can be monitored and controlled through a single interface.

The prototype is developed using Flutter and Dart, with additional Python-based machine-learning components for natural language command classification and face recognition.

The application presents a dashboard for monitoring different villa zones, controlling devices, checking environmental conditions, and interacting with a conversational assistant.

## Main Features

### 1. Smart Villa Dashboard
- Centralized overview of villa conditions and device activity.
- Monitoring of six villa zones: Living Room, Bedroom, Kitchen, Gym, Garage, and Garden.
- Summary of power consumption, water level, indoor air quality, and connected devices.

### 2. Smart Device Management
- Add and manage devices across different rooms.
- Organize devices by category, room, and device type.
- Control simulated devices such as air conditioners, lights, plugs, speakers, cameras, and water valves.

### 3. Environmental and Resource Monitoring
- Indoor temperature and humidity monitoring.
- CO₂ level and outdoor air-quality indicators.
- Water tank and soil moisture monitoring.
- Simulated power-consumption tracking.

### 4. Home Security
- Gate and garage status management.
- Visitor-alert interface with options to allow, block, or enrol a visitor.
- Face-recognition functionality explored through a separate Python-based ML component.

### 5. Conversational Smart Villa Assistant
- A chat-based interface for interacting with the villa.
- Supports example commands such as:
  - "Cool the bedroom to 21."
  - "Turn off everything in kitchen."
  - "Show garage camera."
  - "How much power am I using?"
  - "Good night."
- Supports command interpretation and predefined actions through the current application prototype.

---

## Machine Learning Components

Two machine-learning components were explored as part of the project.

### Natural Language Processing for Smart Home Commands

A text-classification pipeline was developed to identify user intentions from natural-language smart-home commands.

**Methods and technologies:**
- TF-IDF feature extraction using unigram and bigram features.
- Logistic Regression for intent classification.
- Custom-labelled command dataset.
- Entity extraction for room names, temperature values, and requested actions.
- Model serialization using Joblib.

The intended command categories include device control, security, camera access, air quality, power and water monitoring, and predefined home routines.

### Face Recognition and Self-Learning Visitor Management

A face-recognition prototype was developed to explore identity recognition and visitor handling.

**Methods and technologies:**
- MTCNN for face detection.
- InceptionResnetV1 (FaceNet), pretrained on VGGFace2, for facial feature extraction.
- 512-dimensional face embeddings.
- Similarity-based identity matching.
- Confidence thresholds for visitor decisions.
- An owner-feedback mechanism for handling uncertain matches.
- Face embedding storage using Pickle.

The prototype explores how known identities can be enrolled and how uncertain or unfamiliar visitors can be handled through a review process.

---

## System Architecture

The project can be understood through the following components:

```text
             SMART VILLA SYSTEM
                     |
          Flutter-Based Application
                     |
       +-------------+-------------+
       |             |             |
    Dashboard    Device Control  Security
       |             |             |
       +-------------+-------------+
                     |
             Assistant Interface
                     |
           Machine Learning Layer
                /         \
               /           \
        NLP Command     Face Recognition
        Classification  and Visitor Handling
```

The Flutter application provides the user interface and prototype control logic, while the Python scripts contain the separate machine-learning experiments.

---

## Technologies Used

| Area | Technologies |
|---|---|
| Application Development | Flutter, Dart |
| Machine Learning | Python, Scikit-learn |
| Natural Language Processing | TF-IDF, Logistic Regression |
| Face Recognition | PyTorch, MTCNN, FaceNet |
| Model Storage | Joblib, Pickle |
| Development Environment | Kaggle Notebooks, GitHub |

---

## Repository Structure

```text
smart-villa-management-system/
│
├── lib/
│   └── main.dart
│
├── self learning ML model/
│   ├── self_learning_AI_MLmodel.py
│   └── self_learning_face_recognition_MLmodel.py
│
├── Thesis_Report.pdf
└── README.md
```

---

## Project Demonstration

Scan the QR code below to access the project preview.

<img width="252" height="256" alt="Smart Villa project preview QR code" src="https://github.com/user-attachments/assets/87078a3d-9d8f-49e1-b7b9-c2ef4a0bdcb3" />

---

## Project Scope and Current Status

This repository contains the Flutter application prototype, Python-based machine-learning scripts, and the undergraduate thesis report.

The current Flutter implementation uses simulated sensor readings, device states, and camera-stream placeholders to demonstrate the system interface and interaction flow. The Python ML components are maintained as separate experimental implementations and are not currently integrated into the Flutter application as live inference services.

The project therefore represents a prototype and academic exploration of an integrated smart villa management system, rather than a fully deployed IoT installation connected to physical devices.

---

## Academic Context

**Project Type:** Undergraduate Thesis  
**Thesis Title:** Villa Sense: IoT-based Smart Villa Management System  
**Student:** Yeasin Arafath  
**Programme:** B.Sc. in Computer Science and Engineering  
**Institution:** Bandarban University, Bangladesh

For further technical details and the academic discussion of the project, see the [Thesis Report](Thesis_Report.pdf).
