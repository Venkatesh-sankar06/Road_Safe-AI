RoadSafe AI – Accident Severity Prediction

📌 Project Overview

RoadSafe AI is a Machine Learning-based application designed to predict road accident severity using accident-related data.

The project uses historical road accident data to identify patterns and predict the severity level of accidents based on different environmental and road conditions.

The main objective is to support road safety analysis through Machine Learning and provide insights into accident severity.

🎯 Objectives

* Predict road accident severity using Machine Learning.
* Analyze important accident-related features.
* Process and prepare accident data for model training.
* Build an interactive application using Streamlit.
* Help understand factors associated with road accident severity.

🛠️ Technologies Used

* Python
* Pandas
* NumPy
* Scikit-learn
* Streamlit
* Matplotlib
* Joblib / Pickle
* Machine Learning

📂 Project Structure

RoadSafe-AI/
│
├── App.py
├── roadsafe_ai.py
├── roadsafe_cleaned.csv
├── roadsafe_features.py
├── roadsafe_model.pkl
└── train_test.py

📄 File Descriptions

1. App.py

* Main Streamlit application.
* Provides the user interface.
* Allows users to enter accident-related details.
* Displays the predicted accident severity.

2. roadsafe_ai.py

* Contains the main RoadSafe AI project logic.
* Handles the prediction workflow.
* Connects the processed input features with the trained model.

3. roadsafe_cleaned.csv

* Contains the cleaned accident dataset.
* The project uses a selected dataset of 10,000 records.
* Used for data analysis and Machine Learning.

4. roadsafe_features.py

* Handles feature preparation and processing.
* Converts input data into the required format for prediction.
* Helps maintain consistency between training and prediction.

5. roadsafe_model.pkl

* Contains the saved trained Machine Learning model.
* Used to predict accident severity.
* Avoids retraining the model every time the application runs.

6. train_test.py

* Handles the model training and testing process.
* Splits the dataset into training and testing sets.
* Trains the Machine Learning model.
* Evaluates model performance.

⚙️ Project Workflow

1. Dataset Collection
2. Data Cleaning and Preprocessing
3. Feature Engineering
4. Train-Test Split
5. Machine Learning Model Training
6. Model Evaluation
7. Model Saving
8. Streamlit Application Development
9. Accident Severity Prediction

📊 Dataset

* Dataset: Road Accident Dataset
* Selected Records: 10,000
* Target Variable: Severity
* Dataset format: CSV

🚀 How to Run the Project

Step 1: Clone the Repository

git clone https://github.com/Venkatesh-sankar06/Road_Safe-AI.git

Step 2: Navigate to the Project Folder

cd Road_Safe-AI

Step 3: Install Required Libraries

pip install pandas numpy scikit-learn streamlit matplotlib joblib

Step 4: Run the Application

streamlit run App.py

💡 Key Features

* Accident severity prediction.
* Machine Learning-based analysis.
* Processed accident dataset.
* Interactive Streamlit interface.
* Saved model for prediction.

🔮 Future Enhancements

* Real-time accident data integration.
* Advanced accident risk analysis.
* Interactive geographical accident visualization.
* Improved model performance.
* Explainable AI integration.

👨‍💻 Project

Project Name: RoadSafe AI

Domain: Artificial Intelligence and Machine Learning

Objective: Road Accident Severity Prediction
