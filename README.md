# House Price Prediction System using ML.NET

A C# machine learning project that uses ML.NET to predict median housing values in California based on historical housing and demographic data. The project demonstrates an end-to-end regression workflow, from loading and preparing data to training and evaluating a baseline model.

**Project status:** In development — data preparation, model training and evaluation implemented through Lesson 5.

## Features

- CSV dataset loading using ML.NET and strongly typed C# models.
- Exploratory data analysis, including missing values and categorical distributions.
- Missing-value imputation using the training-set mean.
- One-hot encoding of categorical features.
- Feature concatenation and Min-Max normalization.
- Reproducible training and testing split using a fixed random seed.
- Linear regression model training using SDCA.
- Model evaluation using MAE, MSE, RMSE and R².
- Training and testing performance comparison.

## Technologies

| Technology | Purpose |
|---|---|
| C# | Application development |
| .NET 10 | Console application runtime |
| ML.NET (`Microsoft.ML`) | Data preparation, training and evaluation |
| LINQ | Dataset exploration |
| CSV | Dataset storage |

## Dataset

The project uses the [California Housing Prices dataset](https://www.kaggle.com/datasets/camnugent/california-housing-prices), containing 20,640 records in its standard version.

Each record represents a geographical census block group, not an individual house.

| CSV column | Description |
|---|---|
| `longitude` | Geographical longitude |
| `latitude` | Geographical latitude |
| `housing_median_age` | Median housing age in years |
| `total_rooms` | Total rooms in the area |
| `total_bedrooms` | Total bedrooms in the area |
| `population` | Population of the area |
| `households` | Number of households |
| `median_income` | Median income, in units of $10,000 |
| `median_house_value` | Target median housing value in US dollars |
| `ocean_proximity` | Categorical location relative to the ocean |

The standard dataset contains 207 missing `total_bedrooms` values. These are handled during preprocessing.

## Project Structure

```text
HousePricePrediction/
├── Data/
│   └── housing.csv
├── Models/
│   └── HousingData.cs
├── Program.cs
├── HousePricePrediction.csproj
└── README.md
```

## Machine Learning Workflow

```mermaid
flowchart TD
    A[Load housing.csv] --> B[Explore dataset]
    B --> C[Split dataset]
    C --> D[Training data: approximately 80%]
    C --> E[Testing data: approximately 20%]
    D --> F[Replace missing values]
    F --> G[One-hot encoding]
    G --> H[Concatenate features]
    H --> I[Min-Max normalization]
    I --> J[SDCA regression training]
    J --> K[Trained pipeline]
    K --> L[Generate test predictions]
    E --> L
    L --> M[Evaluate model]
```

### Data Preparation

The dataset is loaded into an `IDataView` using `LoadFromTextFile<HousingData>()`. The `MedianHouseValue` property is mapped to the ML.NET `Label` column.

The preprocessing pipeline replaces missing bedroom values with the training-set mean, converts `OceanProximity` into a numerical vector using one-hot encoding, combines the input columns into a `Features` vector, and applies Min-Max normalization.

The dataset is split before fitting the pipeline to prevent preprocessing statistics from leaking from the testing data into training.

### Model Training

The baseline model uses **Stochastic Dual Coordinate Ascent (SDCA)**, an optimization algorithm for training linear regression models.

```csharp
.Append(mlContext.Regression.Trainers.Sdca(
    labelColumnName: "Label",
    featureColumnName: "Features"));

ITransformer trainedModel = pipeline.Fit(trainingData);
IDataView predictions = trainedModel.Transform(testingData);
```

`Fit()` learns preprocessing parameters and model weights from training data. `Transform()` applies the fitted pipeline to generate predictions without retraining. Predicted values are stored in the `Score` column.

## Model Evaluation

The model is evaluated by comparing actual housing values (`Label`) with predicted values (`Score`).

```csharp
var metrics = mlContext.Regression.Evaluate(
    predictions,
    labelColumnName: "Label",
    scoreColumnName: "Score");
```

| Metric | Description | Ideal value |
|---|---|---:|
| MAE — Mean Absolute Error | Average absolute difference between actual and predicted values, in dollars | 0 |
| MSE — Mean Squared Error | Average squared prediction error; penalizes large errors more heavily | 0 |
| RMSE — Root Mean Squared Error | Square root of MSE, expressed in dollars | 0 |
| R² — R-Squared | Reduction in squared error relative to predicting the mean of the evaluated actual values | 1 |

R² is not classification accuracy and can be negative. Training and testing metrics can be compared to identify potential overfitting or underfitting.

### Evaluation Results

Actual benchmark results have not yet been recorded in this README. Run the application to obtain the metrics for your dataset and configuration.

## Getting Started

### Prerequisites

- [.NET 10 SDK](https://dotnet.microsoft.com/download/dotnet/10.0)
- Visual Studio or Visual Studio Code (optional)
- California Housing Prices CSV dataset

### Setup and execution

1. Open a terminal in the project directory containing `HousePricePrediction.csproj`.
2. Download the dataset from the link above and place `housing.csv` inside the `Data` directory.
3. Ensure the project references ML.NET. If it does not, install it:

   ```bash
   dotnet add package Microsoft.ML
   ```

4. Ensure the following configuration exists in the project file so the dataset is copied to the output directory:

   ```xml
   <ItemGroup>
       <None Update="Data/housing.csv"
             CopyToOutputDirectory="PreserveNewest" />
   </ItemGroup>
   ```

5. Restore dependencies and run the application:

   ```bash
   dotnet restore
   dotnet run
   ```

The application loads the dataset, trains the regression model and prints evaluation metrics to the console.

## Limitations

- The model predicts area-level median housing values, not individual property prices.
- The historical dataset is not suitable for estimating current market prices without updated data and validation.
- Target values are capped at $500,001 in the standard dataset.
- A random train/test split may produce optimistic results because geographically nearby areas can have similar characteristics.
- SDCA is a linear baseline and may not capture complex nonlinear relationships.

## Development Roadmap

- [x] Project setup and dataset loading
- [x] Dataset exploration and preprocessing
- [x] Feature normalization
- [x] SDCA regression model training
- [x] Model evaluation and training/testing comparison
- [ ] Single prediction and batch inference
- [ ] Feature engineering and model improvement
- [ ] Model persistence (saving and loading)
- [ ] Algorithm comparison and hyperparameter tuning
- [ ] Cross-validation and final model evaluation
- [ ] ASP.NET Core Web API integration
- [ ] Angular frontend integration

## Author

**Hassan Saqlain** — .NET Software Engineer

This project is part of a practical machine learning learning journey using C# and ML.NET.
