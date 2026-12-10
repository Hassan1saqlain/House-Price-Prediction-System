
using HousePricePrediction.Models;
using Microsoft.ML;
using Microsoft.ML.Transforms;

// 1. Initialize ML.NET
MLContext mlContext = new MLContext(seed: 42);

// 2. Load the dataset
string dataPath = Path.Combine(
    AppContext.BaseDirectory,
    "Data",
    "housing.csv"
);

IDataView dataView = mlContext.Data
    .LoadFromTextFile<HousingData>(
        path: dataPath,
        hasHeader: true,
        separatorChar: ','
    );

Console.WriteLine("Dataset loaded successfully!");

// 3. Split the dataset
var dataSplit = mlContext.Data.TrainTestSplit(
    dataView,
    testFraction: 0.2,
    seed: 42
);

IDataView trainingData = dataSplit.TrainSet;
IDataView testingData = dataSplit.TestSet;

Console.WriteLine("Dataset split successfully!");

// 4. Build the machine learning pipeline
var pipeline = mlContext.Transforms

    // Handle missing values
    .ReplaceMissingValues(
        outputColumnName: "TotalBedrooms",
        inputColumnName: "TotalBedrooms",
        replacementMode:
            MissingValueReplacingEstimator
                .ReplacementMode.Mean
    )

    // Convert categorical data
    .Append(
        mlContext.Transforms.Categorical.OneHotEncoding(
            outputColumnName: "OceanProximityEncoded",
            inputColumnName: "OceanProximity"
        )
    )

    // Combine input features
    .Append(
        mlContext.Transforms.Concatenate(
            "Features",
            "Longitude",
            "Latitude",
            "HousingMedianAge",
            "TotalRooms",
            "TotalBedrooms",
            "Population",
            "Households",
            "MedianIncome",
            "OceanProximityEncoded"
        )
    )

    // Normalize features
    .Append(
        mlContext.Transforms.NormalizeMinMax(
            outputColumnName: "Features",
            inputColumnName: "Features",
            fixZero: false
        )
    )

    // Add regression algorithm
    .Append(
        mlContext.Regression.Trainers.Sdca(
            labelColumnName: "Label",
            featureColumnName: "Features"
        )
    );

// 5. Train the model
Console.WriteLine("\nTraining model...");

ITransformer trainedModel = pipeline.Fit(trainingData);

Console.WriteLine("Model trained successfully!");

// 6. Generate predictions using testing data
IDataView predictions = trainedModel.Transform(
    testingData
);

Console.WriteLine("Predictions generated successfully!");

// 7. Evaluate the model
var metrics = mlContext.Regression.Evaluate(
    predictions,
    labelColumnName: "Label",
    scoreColumnName: "Score"
);

// 8. Display evaluation metrics
Console.WriteLine("\n----- MODEL EVALUATION -----");

Console.WriteLine(
    $"R-Squared: {metrics.RSquared:F4}"
);

Console.WriteLine(
    $"MAE: ${metrics.MeanAbsoluteError:N2}"
);

Console.WriteLine(
    $"MSE: {metrics.MeanSquaredError:N2}"
);

Console.WriteLine(
    $"RMSE: ${metrics.RootMeanSquaredError:N2}"
);

Console.WriteLine(
    $"Loss Function: {metrics.LossFunction:N2}"
);

IDataView trainingPredictions =
    trainedModel.Transform(trainingData);

var trainingMetrics = mlContext.Regression.Evaluate(
    trainingPredictions,
    labelColumnName: "Label",
    scoreColumnName: "Score"
);

Console.WriteLine("\n----- TRAINING VS TESTING -----");

Console.WriteLine(
    $"Training R-Squared: {trainingMetrics.RSquared:F4}"
);

Console.WriteLine(
    $"Testing R-Squared: {metrics.RSquared:F4}"
);

Console.WriteLine(
    $"Training RMSE: ${trainingMetrics.RootMeanSquaredError:N2}"
);

Console.WriteLine(
    $"Testing RMSE: ${metrics.RootMeanSquaredError:N2}"
);

Console.WriteLine(
    $"Training MAE: ${trainingMetrics.MeanAbsoluteError:N2}"
);

Console.WriteLine(
    $"Testing MAE: ${metrics.MeanAbsoluteError:N2}"
);
Console.WriteLine("\nLesson 5 completed successfully!");


