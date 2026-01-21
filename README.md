# House Price Prediction System

**Name:** Oluwalase Soboyejo  
**Matric Number:** 23CD034363  
**Course:** CSC334 - Python Programming II  
**Session:** 2025/2026

---

## 📋 Project Overview

This project implements a **House Price Prediction System** using Machine Learning. The system predicts house prices based on relevant features from the "House Prices: Advanced Regression Techniques" dataset.

### Features Used (6 of 9 recommended)

| Feature | Description |
|---------|-------------|
| **OverallQual** | Overall material and finish quality (1-10) |
| **GrLivArea** | Above grade (ground) living area in square feet |
| **TotalBsmtSF** | Total square feet of basement area |
| **GarageCars** | Size of garage in car capacity |
| **YearBuilt** | Original construction date |
| **FullBath** | Number of full bathrooms above grade |

---

## 🛠️ Technology Stack

- **Backend:** Flask (Python Web Framework)
- **Machine Learning:** scikit-learn (Random Forest Regressor)
- **Data Processing:** pandas, numpy
- **Model Persistence:** Joblib
- **Frontend:** HTML5, CSS3, JavaScript
- **Deployment:** Render.com

---

## 📁 Project Structure

```
HousePrice_Project_OluwalaseSoboyejo_23CD034363/
│
├── app.py                              # Flask web application
├── requirements.txt                    # Python dependencies
├── README.md                           # Project documentation
├── HousePrice_hosted_webGUI_link.txt   # Submission information
│
├── model/
│   ├── model_building.ipynb            # Jupyter notebook for model development
│   ├── train_model.py                  # Python script for training
│   └── house_price_model.pkl           # Trained model file
│
├── static/
│   └── style.css                       # CSS stylesheet
│
└── templates/
    └── index.html                      # Web interface template
```

---

## 🚀 Getting Started

### Prerequisites

- Python 3.8 or higher
- pip (Python package manager)

### Installation

1. **Clone the repository:**
   ```bash
   git clone https://github.com/your-username/HousePrice_Project_OluwalaseSoboyejo_23CD034363.git
   cd HousePrice_Project_OluwalaseSoboyejo_23CD034363
   ```

2. **Create a virtual environment (recommended):**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Train the model (if model file doesn't exist):**
   ```bash
   cd model
   python train_model.py
   cd ..
   ```

5. **Run the application:**
   ```bash
   python app.py
   ```

6. **Open your browser and navigate to:**
   ```
   http://localhost:5000
   ```

---

## 📊 Model Development

### Algorithm: Random Forest Regressor

Random Forest was chosen because:
- Handles non-linear relationships well
- Robust to outliers
- Provides feature importance rankings
- Generally performs well without extensive hyperparameter tuning

### Preprocessing Steps

1. **Missing Value Handling:** Median imputation for numerical features
2. **Feature Scaling:** StandardScaler for normalization
3. **Train-Test Split:** 80% training, 20% testing

### Model Parameters

```python
RandomForestRegressor(
    n_estimators=100,
    max_depth=15,
    min_samples_split=5,
    min_samples_leaf=2,
    random_state=42
)
```

### Evaluation Metrics

- **MAE (Mean Absolute Error):** Average absolute difference between predicted and actual values
- **MSE (Mean Squared Error):** Average squared difference
- **RMSE (Root Mean Squared Error):** Square root of MSE
- **R² Score:** Proportion of variance explained by the model

---

## 🌐 Web Application

The Flask web application provides:

- **User-friendly interface** for inputting house features
- **Real-time predictions** using the trained model
- **Input validation** with helpful error messages
- **Responsive design** that works on mobile devices

### API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | Home page with prediction form |
| `/predict` | POST | Submit features and get prediction |
| `/health` | GET | Health check endpoint |
| `/api/features` | GET | Get feature information |

---

## 🚀 Deployment

### Deploy to Render.com

1. Create a new Web Service on Render
2. Connect your GitHub repository
3. Configure the service:
   - **Build Command:** `pip install -r requirements.txt`
   - **Start Command:** `gunicorn app:app`
4. Deploy!

### Environment Variables

- `PORT` - Port number (automatically set by Render)

---

## 📝 Files Description

| File | Description |
|------|-------------|
| `app.py` | Main Flask application with routes and prediction logic |
| `requirements.txt` | List of Python packages required |
| `model/model_building.ipynb` | Jupyter notebook with EDA and model training |
| `model/train_model.py` | Standalone script to train and save the model |
| `model/house_price_model.pkl` | Serialized model, scaler, and feature list |
| `templates/index.html` | HTML template for the web interface |
| `static/style.css` | CSS styles for the application |

---

## 🔗 Links

- **Live Application:** [To be updated after deployment]
- **GitHub Repository:** [To be updated after creating repository]
- **Dataset Source:** [Kaggle - House Prices Competition](https://www.kaggle.com/c/house-prices-advanced-regression-techniques)

---

## 📄 License

This project is created for educational purposes as part of CSC334 - Python Programming II coursework.

---

## 🙏 Acknowledgments

- Kaggle for providing the House Prices dataset
- Course instructor for the project guidelines
- scikit-learn and Flask communities for excellent documentation

---

**Submission Deadline:** Friday, January 22, 2026, on or before 11:59 PM