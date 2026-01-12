# 🎬 Movie Recommendation System

A beautiful, interactive movie recommendation system built with Streamlit that suggests similar movies based on content descriptions using machine learning.

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-1.52+-red.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)

## ✨ Features

- 🔐 **User Authentication** - Secure login and signup system
- 🎥 **2,850+ Movies** - Extensive movie database
- 🤖 **ML-Powered Recommendations** - Uses TF-IDF and K-Nearest Neighbors
- 🎨 **Beautiful UI** - Dark blue theme with smooth animations
- ⚡ **Fast Performance** - Cached data and model for instant results
- 📱 **Responsive Design** - Works on desktop and mobile

## 🚀 Quick Start

### Prerequisites

- Python 3.8 or higher
- pip package manager

### Installation

1. **Clone the repository:**
   ```bash
   git clone https://github.com/YOUR_USERNAME/movie-recommender.git
   cd movie-recommender
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the application:**
   ```bash
   streamlit run app.py
   ```

4. **Open your browser:**
   - Navigate to `http://localhost:8501`

## 📦 Project Structure

```
movie-recommender/
├── app.py                  # Main Streamlit application
├── movies_content.csv      # Movie dataset (2,850 movies)
├── requirements.txt        # Python dependencies
├── DEPLOYMENT.md          # Deployment guide
├── README.md              # This file
└── .gitignore             # Git ignore rules
```

## 🎯 How It Works

1. **User Authentication:**
   - Sign up with a username and password
   - Login to access the recommendation system

2. **Movie Selection:**
   - Browse through 2,850+ movies
   - Select a movie you like

3. **Get Recommendations:**
   - Click "Get Recommendations"
   - Receive 4 similar movie suggestions
   - View descriptions for each recommendation

## 🧠 Technology Stack

- **Frontend:** Streamlit
- **Data Processing:** Pandas
- **Machine Learning:** 
  - TF-IDF Vectorizer (text feature extraction)
  - K-Nearest Neighbors (similarity matching)
- **Styling:** Custom CSS with dark blue theme

## 📊 Dataset

- **Size:** 2,850 movies
- **File Size:** 1.15 MB
- **Columns:** 
  - `name` - Movie title
  - `description` - Movie plot/synopsis
  - Plus: movie_id, language, released, rating, writer, director, cast, genre

## 🎨 UI Features

- **Dark Blue Theme** (#2D3C59 background)
- **Navy Dropdown Menus** (#0b1f3a)
- **Yellow Action Buttons** (#ffcc00)
- **Smooth Hover Effects**
- **Responsive Layout**

## 🔧 Configuration

### Default User
- **Username:** Admin
- **Password:** admin123

### Customization

Edit `app.py` to customize:
- Color scheme (lines 14-96)
- Number of recommendations (line 197)
- Default users (line 104)

## 📱 Deployment

See [DEPLOYMENT.md](DEPLOYMENT.md) for detailed deployment instructions.

### Quick Deploy to Streamlit Cloud

1. Push code to GitHub
2. Go to [streamlit.io/cloud](https://streamlit.io/cloud)
3. Connect your repository
4. Deploy!

Your CSV file will be included automatically (it's only 1.15 MB).

## 🛡️ Security Notes

⚠️ **Current Implementation:**
- User data is stored in session state (not persistent)
- Users are lost when app restarts
- Suitable for demo/development

🔐 **For Production:**
- Implement database for user management
- Add password hashing
- Use environment variables for secrets

## 🐛 Troubleshooting

### CSV Not Found Error
```bash
# Ensure CSV is in the same directory as app.py
ls movies_content.csv
```

### Module Not Found
```bash
# Reinstall dependencies
pip install -r requirements.txt
```

### Port Already in Use
```bash
# Use a different port
streamlit run app.py --server.port 8502
```

## 📈 Future Enhancements

- [ ] Add user ratings and favorites
- [ ] Implement collaborative filtering
- [ ] Add movie posters/images
- [ ] Include genre-based filtering
- [ ] Add search functionality
- [ ] Implement user profiles
- [ ] Add movie trailers
- [ ] Export recommendations

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## 📄 License

This project is licensed under the MIT License.

## 👨‍💻 Author

Created with ❤️ by [Your Name]

## 🙏 Acknowledgments

- Movie data sourced from public datasets
- Built with [Streamlit](https://streamlit.io/)
- ML powered by [scikit-learn](https://scikit-learn.org/)

---

**⭐ Star this repo if you found it helpful!**
