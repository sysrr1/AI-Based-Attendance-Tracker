# 🚀 Auto-Upload Script for Movie Recommender

Write-Host "--- Initializing Git Repository ---" -ForegroundColor Cyan
git init

Write-Host "--- Adding Files ---" -ForegroundColor Cyan
git add .

Write-Host "--- Committing Changes ---" -ForegroundColor Cyan
git commit -m "Initial Deployment of Movie Recommendation System"

$githubUrl = Read-Host "Please paste your GitHub Repository URL (e.g., https://github.com/username/repo.git)"

if ($githubUrl) {
    Write-Host "--- Connecting to GitHub ---" -ForegroundColor Cyan
    git remote add origin $githubUrl
    git branch -M main
    
    Write-Host "--- Pushing Code to GitHub ---" -ForegroundColor Cyan
    git push -u origin main
    
    Write-Host "`n✅ SUCCESS! Your code is now on GitHub." -ForegroundColor Green
    Write-Host "Next Step: Go to https://share.streamlit.io and deploy this repo!" -ForegroundColor Yellow
} else {
    Write-Host "`n❌ Error: No URL provided. Please run the script again with a valid GitHub URL." -ForegroundColor Red
}
