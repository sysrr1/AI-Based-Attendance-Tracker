# 🚀 Deployment Guide - Movie Recommendation System

## 📋 Pre-Deployment Checklist

✅ **Files to Include:**
- `app.py` - Main Streamlit application
- `requirements.txt` - Python dependencies
- `movies_content.csv` - Movie dataset (1.15 MB)
- `README.md` - Project documentation (optional)

---

## 🌐 Option 1: Deploy to Streamlit Cloud (Recommended)

### **Step 1: Prepare Your Repository**

1. **Install Git** (if not already installed):
   - Download from: https://git-scm.com/downloads

2. **Initialize Git Repository:**
   ```bash
   git init
   git add .
   git commit -m "Initial commit - Movie Recommendation System"
   ```

3. **Create GitHub Repository:**
   - Go to https://github.com/new
   - Create a new repository (e.g., `movie-recommender`)
   - Don't initialize with README (you already have files)

4. **Push to GitHub:**
   ```bash
   git remote add origin https://github.com/YOUR_USERNAME/movie-recommender.git
   git branch -M main
   git push -u origin main
   ```

### **Step 2: Deploy on Streamlit Cloud**

1. **Go to Streamlit Cloud:**
   - Visit: https://streamlit.io/cloud
   - Sign in with GitHub

2. **Deploy Your App:**
   - Click "New app"
   - Select your repository: `YOUR_USERNAME/movie-recommender`
   - Main file path: `app.py`
   - Click "Deploy!"

3. **Wait for Deployment:**
   - Streamlit will install dependencies from `requirements.txt`
   - Your CSV file will be included automatically
   - You'll get a public URL like: `https://your-app.streamlit.app`

---

## 🔧 Option 2: Deploy to Other Platforms

### **Heroku**
```bash
# Create Procfile
echo "web: streamlit run app.py --server.port=$PORT --server.address=0.0.0.0" > Procfile

# Deploy
heroku create your-movie-app
git push heroku main
```

### **Railway**
1. Connect your GitHub repository
2. Add environment variables if needed
3. Railway will auto-detect Streamlit

### **Render**
1. Create new Web Service
2. Connect GitHub repository
3. Build command: `pip install -r requirements.txt`
4. Start command: `streamlit run app.py --server.port=$PORT --server.address=0.0.0.0`

---

## 📦 CSV File Handling

### **Current Setup (Local File)**
✅ Your CSV is only 1.15 MB - small enough to include in Git
✅ No special handling needed
✅ File will persist across deployments

### **Alternative: Cloud Storage (for larger files)**

If your CSV grows larger, you can use cloud storage:

**Google Drive:**
```python
import pandas as pd

# Upload CSV to Google Drive, get shareable link
# Change: https://drive.google.com/file/d/FILE_ID/view?usp=sharing
# To: https://drive.google.com/uc?id=FILE_ID

CSV_URL = "https://drive.google.com/uc?id=YOUR_FILE_ID"
df = pd.read_csv(CSV_URL)
```

**GitHub Raw:**
```python
CSV_URL = "https://raw.githubusercontent.com/USERNAME/REPO/main/movies_content.csv"
df = pd.read_csv(CSV_URL)
```

---

## 🔐 Security Notes

### **User Data Persistence**
⚠️ **Important:** Your current app stores users in `st.session_state`, which means:
- User accounts are **NOT persistent** across sessions
- Users will be lost when the app restarts
- Each user session has its own isolated data

### **For Production:**
Consider adding a database for user management:
- **SQLite** (simple, file-based)
- **PostgreSQL** (robust, cloud-ready)
- **Firebase** (easy authentication)

---

## 🧪 Testing Before Deployment

1. **Test locally:**
   ```bash
   streamlit run app.py
   ```

2. **Check all features:**
   - ✅ Login/Signup works
   - ✅ Movie selection loads
   - ✅ Recommendations display correctly
   - ✅ CSV file loads without errors

3. **Test on different browsers:**
   - Chrome
   - Firefox
   - Safari
   - Edge

---

## 📊 Monitoring After Deployment

- **Streamlit Cloud Dashboard:** Monitor app health, logs, and usage
- **Error Tracking:** Check logs for any CSV loading issues
- **Performance:** Monitor load times with 2,850 movies

---

## 🆘 Troubleshooting

### **CSV Not Found Error**
```
FileNotFoundError: movies_content.csv
```
**Solution:** Ensure CSV is committed to Git:
```bash
git add movies_content.csv
git commit -m "Add movie dataset"
git push
```

### **Memory Issues**
If your CSV grows too large:
1. Use cloud storage (Google Drive, S3)
2. Implement pagination
3. Use database instead of CSV

### **Slow Loading**
- Use `@st.cache_data` (already implemented)
- Consider compressing CSV
- Use Parquet format instead of CSV

---

## 📝 Environment Variables (Optional)

Create `.streamlit/secrets.toml` for sensitive data:
```toml
[database]
url = "your-database-url"

[api]
key = "your-api-key"
```

---

## ✅ Post-Deployment Checklist

- [ ] App loads without errors
- [ ] CSV file is accessible
- [ ] Login/Signup works
- [ ] Movie recommendations work
- [ ] UI looks good on mobile
- [ ] Share URL with friends!

---

## 🎉 Your App is Live!

Once deployed, share your app URL:
- `https://your-app.streamlit.app`

**Enjoy your Movie Recommendation System! 🎬✨**
