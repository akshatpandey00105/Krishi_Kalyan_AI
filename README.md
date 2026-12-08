# 🌾 Krishi Kalyan AI
### AI-Powered Crop Recommendation System

Krishi Kalyan AI is a machine learning-based crop recommendation system designed to help farmers identify suitable crops based on soil nutrients and environmental conditions.

The system uses a **Random Forest Classifier** to analyze agricultural input parameters and recommend the most suitable crops.

## 🎯 Project Objective

The main objective of Krishi Kalyan AI is to support data-driven agricultural decisions by providing crop recommendations based on soil and weather conditions.

It aims to make crop selection easier, smarter, and more accessible through an interactive web application.

## ✨ Key Features

- 🌱 **Crop Recommendation:** Recommends suitable crops based on agricultural parameters.
- 🌦️ **Weather Integration:** Retrieves historical seasonal weather information using location-based search.
- 🧪 **Soil Analysis:** Considers essential soil nutrients and pH levels.
- 🤖 **Machine Learning:** Uses a trained Random Forest classification model.
- 📊 **Alternative Recommendations:** Displays additional suitable crop suggestions.
- 💻 **Interactive Interface:** Built using Streamlit for a simple and user-friendly experience.

## 🧪 Input Parameters

The system considers seven input parameters:

| Parameter | Description |
|---|---|
| Nitrogen (N) | Nitrogen content in soil |
| Phosphorous (P) | Phosphorous content in soil |
| Potassium (K) | Potassium content in soil |
| Temperature | Environmental temperature |
| Humidity | Relative humidity |
| pH | Soil acidity or alkalinity |
| Rainfall | Rainfall information |

## 🌾 Supported Crops

The model supports recommendations across 30 crop categories, including:

Apple, Banana, Barley, Blackgram, Chickpea, Coconut, Coffee, Cotton, Grapes, Groundnut, Jute, Kidney Beans, Lentil, Maize, Mango, Mothbeans, Mungbean, Muskmelon, Mustard, Orange, Papaya, Pearl Millet, Pigeon Peas, Pomegranate, Rice, Sesame, Sorghum, Soybean, Watermelon, and Wheat.

## 🛠️ Technologies Used

- **Python** – Programming language
- **Pandas** – Data manipulation
- **NumPy** – Numerical operations
- **Scikit-learn** – Machine learning and Random Forest
- **Streamlit** – Web application development
- **Joblib** – Saving and loading the trained model
- **Open-Meteo API** – Location-based weather and geocoding data

## 🧠 Machine Learning Model

Krishi Kalyan AI uses a **Random Forest Classifier**, an ensemble learning algorithm that combines multiple decision trees to make classification predictions.

The model is trained using agricultural data containing soil nutrient values and environmental conditions.

The trained model is saved as a `.pkl` file using Joblib and loaded by the Streamlit application for crop prediction.

## 📁 Project Structure

```text
Krishi-Kalyan-AI/
│
├── app.py
├── requirements.txt
├── README.md
│
└── models/
    └── crop_model.pkl
```

## ⚙️ Installation and Setup

Follow these steps to run the project locally.

**1. Clone the repository**

```bash
git clone https://github.com/akshatpandey00105/Krishi-Kalyan-AI.git
```

**2. Navigate to the project directory**

```bash
cd Krishi-Kalyan-AI
```

**3. Install the required dependencies**

```bash
pip install -r requirements.txt
```

**4. Run the Streamlit application**

```bash
streamlit run app.py
```

The application will open in your default web browser.

## 🚀 Deployment

The application can be deployed using **Streamlit Community Cloud** by connecting this GitHub repository.

Once deployed, the application can be accessed through its public Streamlit URL.

## 🔮 Future Scope

- Integration of IoT-based soil sensors.
- Support for more regional crops and agricultural datasets.
- Regional language support for improved accessibility.
- Integration of additional agricultural information sources.
- Further improvement in model performance and recommendation reliability.

## 👨‍💻 Project Information

**Project Name:** Krishi Kalyan AI  
**Project Type:** Minor Project  
**Domain:** Artificial Intelligence and Machine Learning  
**Application:** Smart Agriculture and Crop Recommendation

---

### 🌱 Smart Farming | Better Decisions | Sustainable Agriculture

*Krishi Kalyan AI – Empowering smarter agricultural decisions through Artificial Intelligence.*
