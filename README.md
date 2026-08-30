# House Price Prediction in India using Regression Models on Bangalore Dataset

##  Project Overview
This project focuses on predicting house prices in Bangalore using machine learning regression techniques. The analysis uses property-related features such as total square footage, location, number of bedrooms (BHK), bathrooms, and area type to understand the factors influencing house prices and build predictive models.

The project follows an end-to-end machine learning workflow covering data exploration, cleaning, preprocessing, exploratory data analysis, feature engineering, model building, evaluation, and feature importance analysis.

---

##  Objective
The objective of this project is to develop regression models capable of predicting house prices based on various property-related features and to identify the key factors that influence property valuation in the Bangalore housing market.

---

##  Tools & Technologies
- **Python**
- **Jupyter Notebook**
- **Pandas** – Data manipulation and preprocessing
- **NumPy** – Numerical computations
- **Matplotlib** – Data visualization
- **Seaborn** – Statistical visualization
- **Scikit-learn** – Machine learning model development and evaluation

### Machine Learning Models
- Linear Regression
- Decision Tree Regressor
- Random Forest Regressor

### Evaluation Metrics
- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- R² Score

---

##  Dataset
The project uses the **Bangalore Housing Price Dataset**, which contains information about residential properties in Bangalore.

### Main Features
- **area_type** – Type of area/property classification
- **availability** – Availability status of the property
- **location** – Location of the property
- **size** – Number of bedrooms in BHK format
- **total_sqft** – Total area of the property in square feet
- **bath** – Number of bathrooms
- **balcony** – Number of balconies
- **price** – Property price in lakhs

### Target Variable
```text
price
```
The `price` column is the target variable that the regression models are trained to predict.

---

##  Project Workflow

```text
Dataset
  ↓
Data Import
  ↓
Initial Data Exploration
  ↓
Data Cleaning & Preprocessing
  ↓
Exploratory Data Analysis
  ↓
Feature Engineering
  ↓
Data Preparation
  ↓
Model Building
  ↓
Model Evaluation
  ↓
Feature Importance
  ↓
Business Insights & Conclusion
```

---

##  Initial Data Exploration
The dataset was initially examined to understand:
- Dataset shape and dimensions
- Sample records
- Data types
- Numerical and categorical features
- Missing values
- Statistical summary
- Distribution of important variables

Functions such as the following were used:
```python
df.head()
df.shape
df.info()
df.describe()
df.isnull().sum()
```

---

##  Data Cleaning & Preprocessing
The following preprocessing steps were performed:

**Missing Values**
Missing values were identified and handled to ensure that incomplete records did not adversely affect the analysis and model training.

**BHK Extraction**
The `size` column contained values such as:
```text
2 BHK
3 BHK
4 BHK
```
The numerical BHK value was extracted into a new feature: `bhk`

**Total Square Footage Conversion**
The `total_sqft` column contained both single values and ranges such as:
```text
2100-2850
```
Range values were converted into their average numerical value so that the feature could be used for analysis and regression modeling.

**Categorical Variables**
Categorical features, particularly `location`, were prepared for machine learning using appropriate encoding techniques.

**Rare Locations**
Locations with very few observations were grouped into an `other` category to reduce dimensionality and help prevent overfitting.

---

##  Exploratory Data Analysis
Several visualizations were created to understand the relationships between property characteristics and house prices.

**1. Distribution of House Prices**
The price distribution showed a right-skewed pattern, with most properties concentrated in lower and mid-range price segments and a smaller number of high-value properties.

**2. Distribution of Total Square Footage**
The total square footage distribution showed that most properties fall within a moderate size range, while a smaller number of properties have unusually large areas.

**3. Price vs Total Square Footage**
A scatter plot was used to examine the relationship between property area and price.
*Insight:* House price generally increases as total square footage increases, making property area an important factor in price prediction.

**4. Price vs BHK**
A boxplot was used to compare house prices across different BHK categories.
*Insight:* Properties with a higher number of bedrooms generally have higher prices, although considerable variation and outliers are present.

**5. Price vs Bathrooms**
The relationship between the number of bathrooms and property price was analyzed using a boxplot.
*Insight:* Properties with more bathrooms generally command higher prices, suggesting that amenities contribute to property valuation.

**6. Top 10 Locations by Average Price**
The average house price was calculated for different locations and the top 10 were visualized.
*Insight:* Certain premium locations have substantially higher average prices, demonstrating the strong influence of locality on property value.

**7. Distribution of BHK Types**
A count plot was used to examine the frequency of different BHK categories.
*Insight:* 2 BHK and 3 BHK properties form a significant proportion of the properties in the dataset.

**8. Correlation Matrix**
A correlation heatmap was used to examine relationships between numerical features.
*Insight:* Features such as total square footage, BHK, and bathrooms show positive relationships with house price.

**9. Average Price by BHK**
Average property prices were calculated for each BHK category.
*Insight:* Average property price generally increases with the number of bedrooms, reinforcing the relationship between property size and price.

**10. Area Type vs Price**
Property prices were compared across different area types.
*Insight:* Property classification and area type show differences in pricing, indicating that the type of property also contributes to its valuation.

---

##  Feature Engineering
Additional processing was performed after the EDA stage to prepare the dataset for modeling.

**Price per Square Foot**
A new feature was created to represent the price per square foot:
```text
price_per_sqft = price / total_sqft
```
This provides a useful normalized measure for comparing property prices across different property sizes.

**Location Simplification**
Locations with low observation counts were grouped into an `other` category to reduce the number of categorical variables and improve model generalization.

**Redundant Features**
Features that provided limited value or were unsuitable for the final modeling process were considered for removal to reduce unnecessary complexity.

---

##  Model Building
Three regression algorithms were trained and compared.

**1. Linear Regression**
Linear Regression was used as a baseline regression model to establish a reference point for house price prediction.

**2. Decision Tree Regressor**
Decision Tree Regression was used to capture non-linear relationships between property characteristics and house prices.

**3. Random Forest Regressor**
Random Forest Regression was used as an ensemble approach combining multiple decision trees to improve predictive robustness and reduce overfitting.

---

##  Model Evaluation
The models were evaluated using:

**MAE – Mean Absolute Error**
Measures the average absolute difference between actual and predicted house prices.

**RMSE – Root Mean Squared Error**
Measures prediction error while giving greater weight to larger errors.

**R² Score**
Measures how well the model explains the variation in the target variable, with higher values indicating better explanatory performance.

---

##  Model Performance
The best-performing models achieved the following R² scores:

| Model | R² Score |
|---|---|
| Decision Tree Regressor | 94.74% |
| Random Forest Regressor | 95.33% |
| Linear Regression | 44.26% |

The Random Forest Regressor achieved the highest R² score of 95.33%, making it the best-performing model among the evaluated models.

---

##  Feature Importance
Feature importance was analyzed using the Random Forest model to identify the variables contributing most to house price prediction.

The analysis showed that property-related characteristics such as:
- Total square footage
- Location
- BHK
- Bathrooms
- Other property characteristics

play an important role in determining house prices.

---

##  Business Insights
The analysis provides several useful insights for the real estate market:
- Property size is one of the major factors influencing house prices.
- Location has a significant impact on property valuation, with premium locations commanding higher prices.
- Properties with more BHKs and bathrooms generally have higher market values.
- Bangalore's housing market contains distinct price segments across different locations and property types.
- A machine learning model can help real estate platforms and property owners estimate prices using historical market data.
- The Random Forest model provides strong predictive performance and can serve as a useful decision-support tool for property valuation.

---

##  Challenges Faced & Solutions

**1. Missing Values**
Several columns contained missing values.
*Solution:* Missing records were identified and handled during the data-cleaning stage to ensure that the dataset was suitable for analysis and modeling.

**2. Inconsistent `total_sqft` Values**
The `total_sqft` feature contained values represented as ranges rather than single numerical values.
*Solution:* A custom conversion function was used to calculate the average of range values and convert the feature into a numerical format.

**3. BHK Stored as Text**
The `size` column stored BHK information in string format.
*Solution:* The numerical BHK value was extracted and stored as a separate numerical feature.

**4. High Number of Locations**
The `location` feature contained a large number of unique categories.
*Solution:* Rare locations were grouped into an `other` category to reduce dimensionality and improve model generalization.

**5. Categorical Data in Correlation Analysis**
Attempting to calculate correlations using categorical columns resulted in a conversion error.
*Solution:* Only numerical features were selected when generating the correlation matrix.

**6. Outliers**
Extreme property sizes and prices were observed during EDA.
*Solution:* Outliers were identified during the analysis and appropriate preprocessing was performed to improve the reliability of the modeling process.

---

##  Project Structure

```text
House-Price-Prediction-in-India-using-Regression-Models-on-Bangalore-Dataset/
│
├── bengaluru_house_prices.csv
├── House_Price_Prediction.ipynb
└── README.md
```

---

##  How to Run the Project

1. Clone the repository
```bash
   git clone https://github.com/omhunagund/House-Price-Prediction-in-India-using-Regression-Models-on-Bangalore-Dataset.git
```
2. Navigate to the project directory
```bash
   cd House-Price-Prediction-in-India-using-Regression-Models-on-Bangalore-Dataset
```
3. Install the required libraries
```bash
   pip install pandas numpy matplotlib seaborn scikit-learn jupyter
```
4. Launch Jupyter Notebook
```bash
   jupyter notebook
```
5. Open the notebook
   Open the `.ipynb` file and execute the cells sequentially.

---

##  Project Outcome
This project demonstrates an end-to-end machine learning workflow for predicting house prices using Bangalore housing data.

After data cleaning, preprocessing, exploratory analysis, feature engineering, and model comparison, the Random Forest Regressor achieved an R² score of 95.33%, while the Decision Tree Regressor achieved 94.74%.

The analysis also identified property size, location, BHK, and bathrooms as important factors influencing house prices.

---

##  Author
**Om Hunagund**
GitHub: [github.com/omhunagund](https://github.com/omhunagund)