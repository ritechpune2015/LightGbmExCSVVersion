using LightGbmEx.Dtos;
using Microsoft.ML;
using Microsoft.ML.Trainers.LightGbm;

namespace LightGbmEx
{
    internal class Program
    {
        static void Main(string[] args)
        {
            //var mlContext = new MLContext(seed: 1);

            //var data = mlContext.Data.LoadFromTextFile<EmployeeData>("d:\\EmployeeSalaryDataset.csv", hasHeader: true, separatorChar: ',');

            //var split = mlContext.Data.TrainTestSplit(data, testFraction: 0.2);

            //var pipeline = mlContext.Transforms.Concatenate("Features", nameof(EmployeeData.Experience), nameof(EmployeeData.SkillScore), nameof(EmployeeData.CertificationCount), nameof(EmployeeData.CommunicationScore), nameof(EmployeeData.ProjectsCompleted))
            //      .Append(mlContext.Regression.Trainers.LightGbm(
            //           labelColumnName: "Salary",
            //           featureColumnName: "Features"
            //          ));

            //var model = pipeline.Fit(split.TrainSet); //training 

            //// generate predictions on testset parameters 
            //var predictions = model.Transform(split.TestSet);

            //var metrics = mlContext.Regression.Evaluate(predictions, labelColumnName: "Salary", scoreColumnName: "Score");
            //Console.WriteLine($"R²: {metrics.RSquared}");
            //Console.WriteLine($"MAE: {metrics.MeanAbsoluteError}");
            //Console.WriteLine($"MSE: {metrics.MeanSquaredError}");
            //Console.WriteLine($"RMSE: {metrics.RootMeanSquaredError}");


            ////prediction engine
            //var predictionEngine = mlContext.Model.CreatePredictionEngine<EmployeeData, SalaryPrediction>(model);

            //var employee = new EmployeeData
            //{
            //    Experience = 18,
            //    SkillScore = 9,
            //    CertificationCount = 5,
            //    CommunicationScore = 8,
            //    ProjectsCompleted = 15
            //};

            //var prediction = predictionEngine.Predict(employee);
            //Console.WriteLine("Predicted Salary: " + prediction.Score);


            var mlContext = new MLContext(seed: 1);

            var data = mlContext.Data.LoadFromTextFile<EmployeeData>("d:\\EmployeeSalaryDataset.csv", hasHeader: true, separatorChar: ',');

            var split = mlContext.Data.TrainTestSplit(data, testFraction: 0.2);
            var options =
new LightGbmRegressionTrainer.Options
{
    LabelColumnName = "Salary",
    FeatureColumnName = "Features",
    LearningRate = 0.05,
    NumberOfIterations = 1000,
    NumberOfLeaves = 63,
    MinimumExampleCountPerLeaf = 20
};


            var pipeline = mlContext.Transforms.Concatenate("Features", nameof(EmployeeData.Experience), nameof(EmployeeData.SkillScore), nameof(EmployeeData.CertificationCount), nameof(EmployeeData.CommunicationScore), nameof(EmployeeData.ProjectsCompleted))
                  .Append(mlContext.Regression.Trainers.LightGbm(
                       options
                      ));

            var model = pipeline.Fit(split.TrainSet); //training 

            // generate predictions on testset parameters 
            var predictions = model.Transform(split.TestSet);

            var metrics = mlContext.Regression.Evaluate(predictions, labelColumnName: "Salary", scoreColumnName: "Score");
            Console.WriteLine($"R²: {metrics.RSquared}");
            Console.WriteLine($"MAE: {metrics.MeanAbsoluteError}");
            Console.WriteLine($"MSE: {metrics.MeanSquaredError}");
            Console.WriteLine($"RMSE: {metrics.RootMeanSquaredError}");


            //prediction engine
            var predictionEngine = mlContext.Model.CreatePredictionEngine<EmployeeData, SalaryPrediction>(model);

            var employee = new EmployeeData
            {
                Experience = 18,
                SkillScore = 9,
                CertificationCount = 5,
                CommunicationScore = 8,
                ProjectsCompleted = 15
            };

            var prediction = predictionEngine.Predict(employee);
            Console.WriteLine("Predicted Salary: " + prediction.Score);
        }
    }
}
