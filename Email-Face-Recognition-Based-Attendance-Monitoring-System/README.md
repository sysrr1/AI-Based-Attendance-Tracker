<div align="center">

  <!-- ANIMATED TYPING HEADER -->
  <img src="https://readme-typing-svg.demolab.com?font=Fira+Code&weight=600&size=30&duration=4000&pause=1000&color=3B82F6&center=true&vCenter=true&width=600&lines=Face+Recognition+Attendance+System;Advanced+AI+Security;Smart+Monitoring" alt="Typing SVG" />
  
  <br>

  <!-- LOGO / BANNER PLACEHOLDER -->
  <!-- Replace with your actual logo or project screenshot -->
  <img src="static/banner_placeholder.png" alt="Project Banner" width="100%" style="border-radius: 10px; box-shadow: 0px 0px 20px rgba(59, 130, 246, 0.5);">

  <br><br>

  <!-- BADGES -->
  <p>
    <a href="#">
      <img src="https://img.shields.io/badge/Python-3.8%2B-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python">
    </a>
    <a href="#">
      <img src="https://img.shields.io/badge/FastAPI-005571?style=for-the-badge&logo=fastapi" alt="FastAPI">
    </a>
    <a href="#">
      <img src="https://img.shields.io/badge/OpenCV-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white" alt="OpenCV">
    </a>
    <a href="#">
      <img src="https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch">
    </a>
    <a href="#">
      <img src="https://img.shields.io/badge/SQLite-003B57?style=for-the-badge&logo=sqlite&logoColor=white" alt="SQLite">
    </a>
  </p>

  <h3>🚀 Intelligent Face Recognition & Attendance Automation System</h3>
  
  <p>
    <i>Next-Gen Attendance tracking with Liveness Detection, Quality Assessment, and Smart Reporting.</i>
  </p>

</div>

---

## 📑 Table of Contents
- [✨ Key Features](#-key-features)
- [🛠️ System Architecture](#-system-architecture)
- [📦 Installation](#-installation)
- [🚦 Usage Guide](#-usage-guide)
  - [Web Dashboard](#web-dashboard-fastapi)
  - [Desktop App](#desktop-app-tkinter)
- [⚙️ Configuration](#-configuration)
- [🧠 ML Capabilities](#-ml-capabilities)
- [📈 Analytics & Reporting](#-analytics--reporting)
- [🤝 Contributing](#-contributing)
- [📜 License](#-license)

---

## ✨ Key Features

This system is not just a face detector; it is a **comprehensive security suite** designed for robustness and ease of use.

| Feature | Description |
| :--- | :--- |
| **🤖 Dual Interface** | Run as a comprehensive **Web App (FastAPI)** or a standalone **Desktop App (Tkinter)**. |
| **👤 Real-Time Recognition** | Identifies registered users in milliseconds using advanced embeddings (FaceNet/PyTorch). |
| **🛡️ Liveness Detection** | Anti-spoofing layer to prevent photo/video attacks (ensures the person is real). |
| **📊 Quality Assurance** | Automatically assesses image quality (blur, lighting, angle) before acceptance. |
| **📩 Smart Reporting** | Auto-generates detailed CSV reports and specific formatted **Emails** to admins. |
| **📉 Analytics Dashboard** | Visual charts, attendance rates, and daily insights accessible via the web UI. |
| **⚡ High Performance** | Optimized multi-threaded processing for smooth video feeds. |
| **🔐 Secure Auth** | Password-hashing (Bcrypt) and session management for admin access. |

---

## 🛠️ System Architecture

Here is the high-level data flow of the application using **Mermaid**:

```mermaid
graph TD
    A[User/Camera] -->|Video Feed| B(Face Detector)
    B -->|Face ROI| C{Quality Check}
    C -- Pass --> D[Liveness Detector]
    C -- Fail --> X[Discard Frame]
    D -- Real --> E[Face Recognizer]
    D -- Spoof --> Y[Alert: Spoofing]
    E -->|Embeddings| F{Match DB?}
    F -- Found --> G[Mark Attendance]
    F -- Unknown --> H[Label: Unknown]
    G --> I[(SQLite Database)]
    I --> J[Analytics Engine]
    J --> K[Web Dashboard / Email Report]
```

---

## 📦 Installation

Follow these steps to set up the project locally.

### 1. Clone the Repository
```bash
git clone https://github.com/yourusername/face-attendance-system.git
cd face-attendance-system
```

### 2. Create a Virtual Environment
```bash
# Windows
python -m venv venv
.\venv\Scripts\activate

# Mac/Linux
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```
> **Note:** If you face issues with `dlib` or `torch`, ensure you have the C++ build tools installed.

### 4. Set up Environment Variables
Create a `.env` file in the root directory:
```env
EMAIL_SENDER=your_email@gmail.com
EMAIL_PASSWORD=your_app_password
EMAIL_SMTP_SERVER=smtp.gmail.com
EMAIL_SMTP_PORT=587
ADMIN_PASSWORD=secure_admin_password
```

---

## 🚦 Usage Guide

### Web Dashboard (FastAPI)
Recommended for modern, accessible management.

1. **Run the Server:**
   ```bash
   python server.py
   ```
2. **Access the App:**
   Open your browser and navigate to `http://localhost:8000`.
3. **Features:**
   - Login to view the Dashboard.
   - Start/Stop Attendance Capture via API interactions.
   - View live stats and charts.
   - Manage global settings.

### Desktop App (Tkinter)
Legacy mode for direct local control.

1. **Run the App:**
   ```bash
   python main.py
   ```
2. **Features:**
   - **Register Student:** Enter ID/Name -> Click "Capture Images" -> "Train Model".
   - **Take Attendance:** Click "Track Faces" to start the camera loop.
   - **Email:** Click "Email Report" to send the day's logs.

---

## ⚙️ Configuration

You can tweak the system performance in `core.py` or through the `.env` file.

- **`COOLDOWN_MINUTES`**: Time to wait before marking the same person again (Default: 5).
- **`RECOGNITION_THRESHOLD`**: Confidence level required to accept a match (0.0 - 1.0).
- **`LIVENESS_THRESHOLD`**: Strictness of the anti-spoof check.

---

## 🧠 ML Capabilities

The projects powers itself with industry-standard models:
- **Detection**: MTCNN / HaarCascades (Speed vs Accuracy trade-off).
- **Recognition**: InceptionResnetV1 (FaceNet) pretrained on VGGFace2.
- **Processing**: OpenCV for real-time frame manipulation.

<details>
<summary><b>Click to see Training Process Flow</b></summary>

1. **Capture**: System takes 60-100 samples per user.
2. **Preprocessing**: Images are gray-scaled (if needed), cropped, and aligned.
3. **Embedding**: Images are passed through the deep neural network to generate 128-D vectors.
4. **Classification**: A classifier (KNN/SVM) or distance metric is used to map vectors to User IDs.
5. **Serialization**: The model is saved as `face_model.pkl`.

</details>

---

## 📈 Analytics & Reporting

The system bridges the gap between raw data and actionable insights.

- **Daily Reports**: Who came in and when.
- **Absenteeism**: Easily spot who is missing.
- **Export**: Data is exported to standard CSV formats compatible with Excel/Google Sheets.

---

## 🤝 Contributing

Contributions are what make the open source community such an amazing place to be.
1. Fork the Project
2. Create your Feature Branch (`git checkout -b feature/AmazingFeature`)
3. Commit your Changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the Branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

---

## 📜 License

Distributed under the MIT License. See `LICENSE` for more information.

<br>

<div align="center">
  <img src="https://media.giphy.com/media/26tn33aiTi1jkl6H6/giphy.gif" width="50" alt="Camera Icon">
  <br>
  <b>Built with ❤️ by [Your Name]</b>
</div>
