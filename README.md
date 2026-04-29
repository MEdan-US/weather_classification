# Weather Classification Project

This project aims to perform weather classification using deep learning models. The system is designed to analyze weather patterns and classify them into different categories for accurate weather prediction and analysis.

## Dataset
[Weather Image Recognition-Kaggle](https://www.kaggle.com/datasets/jehanbhathena/weather-dataset)
## Features
- **Weather Data Processing**: Tailored for processing and analyzing weather data.
- **Deep Learning Models**: Utilizes ResNet-121 architecture.
- **Training on Labeled Data**: Built on a dataset labeled with weather categories, enabling the model to learn and predict weather conditions accurately.
- **Performance Metrics**: Model performance evaluated using accuracy, precision, recall, and F1-score.

## Getting Started
### Prerequisites
- Python 3.x
- Required Python packages: PyTorch, Streamlit, Scikit-learn, Pandas, NumPy

## Setup Instructions
1. Clone the repository:
   ```bash
   git clone https://github.com/MEdan-US/weather_classification.git
   cd weather_classification
   ```
2. Create the virtual environment
   ```bash
   conda create --name weather_env -y
   conda activate weather_env
   ```
3. Install the required packages:
   ```bash
   pip install -r requirements.txt
   ```

## Usage
To use the weather classification system:

1. Run the main script:
```
python -m streamlit run app.py
```
2. Follow the prompts to input weather data for classification.
## Demo
<img width="615" height="545" alt="Screenshot 2026-04-29 204216" src="https://github.com/user-attachments/assets/426d057e-df65-4190-aada-38ba3e9988a7" />

## Acknowledgments
- Thanks to the original authors of machine learning and deep learning models for their significant contributions to classification tasks.
- We appreciate the open-source community for providing various libraries and frameworks that made this project possible.
