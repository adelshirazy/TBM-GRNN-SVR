

%% =========================================================
% MULTIPLE LINEAR REGRESSION (MLR)
%
% Inputs: PSI, DPW, Alpha
% Target: ROP (m/h)
%
% Model development: Training dataset only
% Evaluation:
% 1. Training dataset
% 2. Independent testing dataset
% 3. Complete dataset
%
% Outputs:
% 1. Regression equation
% 2. Performance metrics for all datasets
% 3. Predicted versus measured ROP plots
% 4. Excel files containing prediction results
%% =========================================================

clc;
clear;
close all;

rng(42);

%% 1. Load common dataset and partition

load('Common_Group_Split_5Inputs.mat');

% Select three input variables:
% Original columns: 3, 4, 5
% PSI, DPW, Alpha

XTrain = X(trainIdx, [3 4 5]);
YTrain = Y(trainIdx);

XTest = X(testIdx, [3 4 5]);
YTest = Y(testIdx);

% Complete dataset
XAll = X(:, [3 4 5]);
YAll = Y(:);

% Ensure column vectors
YTrain = YTrain(:);
YTest = YTest(:);

fprintf('\n============================================\n');
fprintf('DATASET INFORMATION\n');
fprintf('============================================\n');

fprintf('Training observations: %d\n', size(XTrain,1));
fprintf('Testing observations : %d\n', size(XTest,1));
fprintf('All observations     : %d\n', size(XAll,1));

%% 2. Fit multiple linear regression
% Model is fitted using training data only.

MLR_Model = fitlm(XTrain, YTrain, ...
    'VarNames', {'PSI','DPW','Alpha','ROP'});

% Extract regression coefficients
b = MLR_Model.Coefficients.Estimate;

fprintf('\n============================================\n');
fprintf('MULTIPLE LINEAR REGRESSION EQUATION\n');
fprintf('============================================\n');

fprintf('ROP = %.6f %+.6f*PSI %+.6f*DPW %+.6f*Alpha\n', ...
    b(1), b(2), b(3), b(4));

%% 3. Predict ROP for all datasets

% Training predictions
YPred_Train = predict(MLR_Model, XTrain);

% Independent testing predictions
YPred_Test = predict(MLR_Model, XTest);

% Complete dataset predictions
YPred_All = predict(MLR_Model, XAll);

% Ensure column vectors
YPred_Train = YPred_Train(:);
YPred_Test = YPred_Test(:);
YPred_All = YPred_All(:);

%% 4. Calculate performance metrics

Metrics_Train = calculateMetrics(YTrain, YPred_Train);

Metrics_Test = calculateMetrics(YTest, YPred_Test);

Metrics_All = calculateMetrics(YAll, YPred_All);

%% 5. Display training performance

fprintf('\n============================================\n');
fprintf('TRAINING PERFORMANCE\n');
fprintf('============================================\n');

fprintf('R    = %.4f\n', Metrics_Train.R);
fprintf('R2   = %.4f\n', Metrics_Train.R2);
fprintf('RMSE = %.4f m/h\n', Metrics_Train.RMSE);
fprintf('MAPE = %.4f %%\n', Metrics_Train.MAPE);

%% 6. Display independent testing performance

fprintf('\n============================================\n');
fprintf('INDEPENDENT TESTING PERFORMANCE\n');
fprintf('============================================\n');

fprintf('R    = %.4f\n', Metrics_Test.R);
fprintf('R2   = %.4f\n', Metrics_Test.R2);
fprintf('RMSE = %.4f m/h\n', Metrics_Test.RMSE);
fprintf('MAPE = %.4f %%\n', Metrics_Test.MAPE);

%% 7. Display complete dataset performance

fprintf('\n============================================\n');
fprintf('COMPLETE DATASET PERFORMANCE\n');
fprintf('============================================\n');

fprintf('R    = %.4f\n', Metrics_All.R);
fprintf('R2   = %.4f\n', Metrics_All.R2);
fprintf('RMSE = %.4f m/h\n', Metrics_All.RMSE);
fprintf('MAPE = %.4f %%\n', Metrics_All.MAPE);

%% 8. Create performance comparison table

Dataset = {'Training'; 'Testing'; 'All Data'};

R = [Metrics_Train.R; ...
     Metrics_Test.R; ...
     Metrics_All.R];

R2 = [Metrics_Train.R2; ...
      Metrics_Test.R2; ...
      Metrics_All.R2];

RMSE = [Metrics_Train.RMSE; ...
        Metrics_Test.RMSE; ...
        Metrics_All.RMSE];

MAPE = [Metrics_Train.MAPE; ...
        Metrics_Test.MAPE; ...
        Metrics_All.MAPE];

ResultsTable = table(Dataset, R, R2, RMSE, MAPE);

fprintf('\n============================================\n');
fprintf('PERFORMANCE COMPARISON TABLE\n');
fprintf('============================================\n');

disp(ResultsTable);

%% 9. Plot predicted versus measured ROP
% Training dataset

figure('Color','w','Name','MLR Training Results');

plotRegressionResult( ...
    YTrain, YPred_Train, ...
    'MLR - Training Dataset');

%% 10. Plot predicted versus measured ROP
% Independent testing dataset

figure('Color','w','Name','MLR Testing Results');

plotRegressionResult( ...
    YTest, YPred_Test, ...
    'MLR - Independent Testing Dataset');

%% 11. Plot predicted versus measured ROP
% Complete dataset

figure('Color','w','Name','MLR All Data Results');

plotRegressionResult( ...
    YAll, YPred_All, ...
    'MLR - Complete Dataset');

%% 12. Create prediction result tables

TrainingResults = table( ...
    YTrain, YPred_Train, ...
    'VariableNames', ...
    {'Measured_ROP','Predicted_ROP'});

TestingResults = table( ...
    YTest, YPred_Test, ...
    'VariableNames', ...
    {'Measured_ROP','Predicted_ROP'});

AllDataResults = table( ...
    YAll, YPred_All, ...
    'VariableNames', ...
    {'Measured_ROP','Predicted_ROP'});

%% 13. Save results in Excel files

writetable(ResultsTable, ...
    'MLR_Performance_Results.xlsx');

writetable(TrainingResults, ...
    'MLR_Training_Predictions.xlsx');

writetable(TestingResults, ...
    'MLR_Testing_Predictions.xlsx');

writetable(AllDataResults, ...
    'MLR_AllData_Predictions.xlsx');

%% 14. Save model and results in MAT file

save('MLR_Model_Results.mat', ...
    'MLR_Model', ...
    'b', ...
    'YPred_Train', ...
    'YPred_Test', ...
    'YPred_All', ...
    'Metrics_Train', ...
    'Metrics_Test', ...
    'Metrics_All', ...
    'ResultsTable');

fprintf('\n============================================\n');
fprintf('ANALYSIS COMPLETED SUCCESSFULLY\n');
fprintf('============================================\n');

fprintf('All results and prediction files have been saved.\n');


%% =========================================================
% LOCAL FUNCTION 1: PERFORMANCE METRICS
%% =========================================================

function Metrics = calculateMetrics(YActual, YPred)

    YActual = YActual(:);
    YPred = YPred(:);

    % Correlation coefficient
    C = corrcoef(YActual, YPred);

    Metrics.R = C(1,2);

    % Coefficient of determination
    SSres = sum((YActual - YPred).^2);

    SStot = sum((YActual - mean(YActual)).^2);

    Metrics.R2 = 1 - SSres/SStot;

    % Root Mean Square Error
    Metrics.RMSE = sqrt(mean((YActual - YPred).^2));

    % Mean Absolute Percentage Error
    validIdx = abs(YActual) > eps;

    Metrics.MAPE = mean( ...
        abs((YActual(validIdx) - YPred(validIdx)) ./ ...
        YActual(validIdx))) * 100;

end


%% =========================================================
% LOCAL FUNCTION 2: REGRESSION PLOT
%% =========================================================

function plotRegressionResult(YActual, YPred, plotTitle)

    YActual = YActual(:);
    YPred = YPred(:);

    % Calculate correlation coefficient
    C = corrcoef(YActual, YPred);

    R = C(1,2);

    % Calculate coefficient of determination
    SSres = sum((YActual - YPred).^2);

    SStot = sum((YActual - mean(YActual)).^2);

    R2 = 1 - SSres/SStot;

    % Calculate RMSE
    RMSE = sqrt(mean((YActual - YPred).^2));

    % Linear fitting
    p = polyfit(YActual, YPred, 1);

    % Determine plot limits
    minVal = min([YActual; YPred]);

    maxVal = max([YActual; YPred]);

    margin = 0.05 * (maxVal - minVal);

    if margin == 0
        margin = 0.05;
    end

    xLine = linspace( ...
        minVal-margin, maxVal+margin, 100);

    yFit = polyval(p, xLine);

    %% Plot

    hold on;
    box on;

    % Measured versus predicted values
    scatter(YActual, YPred, 45, 'filled', ...
        'MarkerFaceAlpha', 0.75);

    % Ideal 1:1 line
    plot(xLine, xLine, 'k--', ...
        'LineWidth', 1.5);

    % Linear regression line
    plot(xLine, yFit, 'r-', ...
        'LineWidth', 1.8);

    xlabel('Measured ROP (m/h)');

    ylabel('Predicted ROP (m/h)');

    title(plotTitle);

    legend('Predicted values', ...
        'Ideal line (Y = X)', ...
        'Linear fit', ...
        'Location','best');

    xlim([minVal-margin, maxVal+margin]);

    ylim([minVal-margin, maxVal+margin]);

    axis square;

    grid on;

    %% Display statistical metrics

    metricText = sprintf( ...
        'R = %.3f\nR^2 = %.3f\nRMSE = %.3f m/h', ...
        R, R2, RMSE);

    text(0.05, 0.95, metricText, ...
        'Units','normalized', ...
        'VerticalAlignment','top', ...
        'BackgroundColor','white', ...
        'EdgeColor',[0.7 0.7 0.7], ...
        'FontSize',10);

    hold off;

end