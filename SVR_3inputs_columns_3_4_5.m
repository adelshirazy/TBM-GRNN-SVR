
%% =========================================================
% SVR MODEL
% Training-only Feature Selection
% Group-based 5-Fold Cross-Validation
% Independent Test Evaluation
%
% Initial inputs: UCS, BTS, PSI, DPW, Alpha
% Final model inputs: PSI, DPW, Alpha
% Original X columns: 3, 4, 5
% Target: ROP (m/h)
%
% NOTE:
% Five-input optimization is performed only to determine
% optimal parameters for permutation feature importance.
% Five-input hyperparameter results are NOT saved to Excel.
%% =========================================================

clc;
clear;
close all;

rng(42);

%% 1. Load Common Group Split

load('Common_Group_Split_5Inputs.mat');

Y = Y(:);
Station = Station(:);
trainIdx = trainIdx(:);
testIdx = testIdx(:);
foldID = foldID(:);

if size(X,1) ~= numel(Y)
    error('Number of rows in X and Y does not match.');
end

if numel(Station) ~= numel(Y)
    error('Station vector has an incorrect length.');
end

XTrain_5 = X(trainIdx,:);
YTrain = Y(trainIdx);
StationTrain = Station(trainIdx);

XTest_5 = X(testIdx,:);
YTest = Y(testIdx);
StationTest = Station(testIdx);

if numel(foldID) ~= numel(YTrain)
    error(['foldID must correspond to training observations only. ' ...
           'Check Common_Group_Split_5Inputs.mat.']);
end

K = 5;

featureNames_5 = {'UCS','BTS','PSI','DPW','Alpha'};

if size(XTrain_5,2) ~= 5
    error('The initial dataset must contain five input variables.');
end

if any(~isfinite(XTrain_5(:))) || ...
   any(~isfinite(XTest_5(:))) || ...
   any(~isfinite(YTrain)) || ...
   any(~isfinite(YTest))

    error('Missing or non-finite values detected in the dataset.');
end

if numel(unique(foldID)) ~= K
    error('The training data must contain exactly five Fold IDs.');
end

fprintf('\n========================================\n');
fprintf('Initial dataset information\n');
fprintf('========================================\n');

fprintf('Training observations: %d\n',size(XTrain_5,1));
fprintf('Testing observations: %d\n',size(XTest_5,1));
fprintf('Initial input variables: %d\n',size(XTrain_5,2));
fprintf('Number of CV folds: %d\n',K);

%% 2. SVR Hyperparameter Grid

boxValues = [0.1 1 10 100 1000];

kernelScaleValues = ...
    [0.1 0.25 0.5 1 2 4 8];

epsilonValues = ...
    [0.01 0.05 0.1 0.2];

nBox = numel(boxValues);
nScale = numel(kernelScaleValues);
nEpsilon = numel(epsilonValues);

nCombinations = nBox*nScale*nEpsilon;

%% 3. Initial Five-input SVR Optimization
% This optimization is used only to determine the optimal
% hyperparameters for training-only permutation importance.
%
% No five-input hyperparameter Excel file is generated.

OOF_RMSE5 = nan(nCombinations,1);

combination = 0;

fprintf('\nStarting five-input SVR optimization...\n');

for b = 1:nBox

    for s = 1:nScale

        for e = 1:nEpsilon

            combination = combination+1;

            Box = boxValues(b);
            KernelScale = kernelScaleValues(s);
            Epsilon = epsilonValues(e);

            Ycv = nan(size(YTrain));

            for k = 1:K

                valIdx = foldID == k;
                trIdx = ~valIdx;

                Xtr = XTrain_5(trIdx,:);
                Ytr = YTrain(trIdx);

                Xval = XTrain_5(valIdx,:);

                % Normalize using training fold only
                [XtrN,xMinCV,xMaxCV] = ...
                    normalizeMinusOneOne(Xtr);

                XvalN = scaleMinusOneOne( ...
                    Xval,xMinCV,xMaxCV);

                [YtrN,yMinCV,yMaxCV] = ...
                    normalizeMinusOneOne(Ytr);

                model = fitrsvm( ...
                    XtrN,YtrN, ...
                    'KernelFunction','gaussian', ...
                    'KernelScale',KernelScale, ...
                    'BoxConstraint',Box, ...
                    'Epsilon',Epsilon, ...
                    'Standardize',false);

                predN = predict(model,XvalN);

                pred = inverseMinusOneOne( ...
                    predN,yMinCV,yMaxCV);

                Ycv(valIdx) = pred;

            end

            % Pooled out-of-fold RMSE
            OOF = calculateMetrics(YTrain,Ycv);

            OOF_RMSE5(combination) = OOF.RMSE;

            fprintf(['Five-input combination %d/%d | ' ...
                'OOF RMSE = %.6f\n'], ...
                combination,nCombinations,OOF.RMSE);

        end
    end
end

%% 4. Determine Optimal Five-input SVR Parameters

[bestOOFRMSE5,bestIndex5] = min(OOF_RMSE5);

% Recover the parameter indices according to the
% actual loop order: BoxConstraint, KernelScale, Epsilon.

bestB5 = floor((bestIndex5-1)/(nScale*nEpsilon))+1;

remainingIndex5 = mod(bestIndex5-1,nScale*nEpsilon);

bestS5 = floor(remainingIndex5/nEpsilon)+1;

bestE5 = mod(remainingIndex5,nEpsilon)+1;

bestBox5 = boxValues(bestB5);
bestKernelScale5 = kernelScaleValues(bestS5);
bestEpsilon5 = epsilonValues(bestE5);

fprintf('\nBest five-input SVR parameters:\n');

fprintf('BoxConstraint = %.4f\n',bestBox5);
fprintf('KernelScale   = %.4f\n',bestKernelScale5);
fprintf('Epsilon       = %.4f\n',bestEpsilon5);

fprintf('Pooled OOF RMSE = %.6f\n',bestOOFRMSE5);

%% 5. Training-only OOF Permutation Feature Importance
% Importance is calculated using validation folds within
% the training dataset only.
%
% The independent test dataset is not used for feature selection.

rng(123);

nPerm = 100;
nFeatures = size(XTrain_5,2);

YcvBase = nan(size(YTrain));

PermutedOOF = nan( ...
    numel(YTrain),nPerm,nFeatures);

fprintf('\n========================================\n');
fprintf('Training-only OOF Permutation Importance\n');
fprintf('========================================\n');

for k = 1:K

    valIdx = foldID == k;
    trIdx = ~valIdx;

    Xtr = XTrain_5(trIdx,:);
    Ytr = YTrain(trIdx);

    Xval = XTrain_5(valIdx,:);

    [XtrN,xMinCV,xMaxCV] = ...
        normalizeMinusOneOne(Xtr);

    XvalN = scaleMinusOneOne( ...
        Xval,xMinCV,xMaxCV);

    [YtrN,yMinCV,yMaxCV] = ...
        normalizeMinusOneOne(Ytr);

    modelCV = fitrsvm( ...
        XtrN,YtrN, ...
        'KernelFunction','gaussian', ...
        'KernelScale',bestKernelScale5, ...
        'BoxConstraint',bestBox5, ...
        'Epsilon',bestEpsilon5, ...
        'Standardize',false);

    % Baseline validation predictions
    predBaseN = predict(modelCV,XvalN);

    predBase = inverseMinusOneOne( ...
        predBaseN,yMinCV,yMaxCV);

    YcvBase(valIdx) = predBase;

    % Permutation importance for each feature
    for j = 1:nFeatures

        fprintf('Fold %d | Feature: %s\n', ...
            k,featureNames_5{j});

        for r = 1:nPerm

            XPerm = Xval;

            randomOrder = randperm(size(Xval,1));

            XPerm(:,j) = Xval(randomOrder,j);

            XPermN = scaleMinusOneOne( ...
                XPerm,xMinCV,xMaxCV);

            predPermN = predict(modelCV,XPermN);

            predPerm = inverseMinusOneOne( ...
                predPermN,yMinCV,yMaxCV);

            PermutedOOF(valIdx,r,j) = predPerm;

        end
    end
end

%% 6. Calculate Permutation Importance

BaselineOOF = calculateMetrics(YTrain,YcvBase);

BaselineRMSE = BaselineOOF.RMSE;

ImportanceValues = nan(nPerm,nFeatures);

for j = 1:nFeatures

    for r = 1:nPerm

        MPerm = calculateMetrics( ...
            YTrain,PermutedOOF(:,r,j));

        ImportanceValues(r,j) = ...
            MPerm.RMSE-BaselineRMSE;

    end
end

ImportanceMean = ...
    mean(ImportanceValues,1,'omitnan')';

ImportanceSD = ...
    std(ImportanceValues,0,1,'omitnan')';

RelativeImportance = ...
    100*ImportanceMean/BaselineRMSE;

SVRImportance5 = table( ...
    featureNames_5', ...
    ImportanceMean, ...
    ImportanceSD, ...
    RelativeImportance, ...
    'VariableNames',{ ...
    'Variable', ...
    'Permutation_Importance', ...
    'SD', ...
    'Relative_Importance_Percent'});

SVRImportance5 = sortrows( ...
    SVRImportance5, ...
    'Permutation_Importance','descend');

disp('Training-only OOF Permutation Importance:');

disp(SVRImportance5);

writetable(SVRImportance5, ...
    'SVR_Training_OOF_Permutation_Importance.xlsx');

writematrix(ImportanceValues, ...
    'SVR_Training_OOF_Permutation_Raw.xlsx');

%% 7. Pearson Correlation Matrix - Training Data Only

CorrelationData = [XTrain_5 YTrain];

CorrelationNames = ...
    {'UCS','BTS','PSI','DPW','Alpha','ROP'};

CorrelationMatrix = corr( ...
    CorrelationData, ...
    'Rows','complete', ...
    'Type','Pearson');

CorrelationTable = array2table( ...
    CorrelationMatrix, ...
    'VariableNames',CorrelationNames, ...
    'RowNames',CorrelationNames);

disp('Pearson Correlation Matrix - Training Data:');

disp(CorrelationTable);

writetable(CorrelationTable, ...
    'SVR_Training_Pearson_Correlation.xlsx', ...
    'WriteRowNames',true);

figure;

heatmap( ...
    CorrelationNames, ...
    CorrelationNames, ...
    CorrelationMatrix);

title('Pearson Correlation Matrix - Training Data');

%% 8. Plot Training-only Permutation Importance

figure;

bar(SVRImportance5.Permutation_Importance);

hold on;

errorbar( ...
    1:height(SVRImportance5), ...
    SVRImportance5.Permutation_Importance, ...
    SVRImportance5.SD, ...
    'k.','LineWidth',1.2);

set(gca, ...
    'XTick',1:height(SVRImportance5), ...
    'XTickLabel',SVRImportance5.Variable);

xtickangle(30);

ylabel('Increase in Pooled OOF RMSE (m/h)');
xlabel('Input Variables');

title('SVR Permutation Importance Based on Training Data');

grid on;

%% 9. Select Three Input Variables
% Selected variables:
% PSI, DPW and Alpha
%
% Original X columns: 3, 4, 5
%
% Selection is based exclusively on training-only analyses.

selectedColumns = [3 4 5];

selectedFeatureNames = ...
    featureNames_5(selectedColumns);

if size(XTrain_5,2) ~= 5 || ...
        any(selectedColumns > size(XTrain_5,2))

    error('The requested input columns [3 4 5] are not available.');

end

if ~isequal( ...
        selectedFeatureNames, ...
        {'PSI','DPW','Alpha'})

    error(['Column mapping mismatch. Expected columns 3, 4, 5 ' ...
           'to represent PSI, DPW and Alpha.']);

end

XTrain = XTrain_5(:,selectedColumns);

XTest = XTest_5(:,selectedColumns);

featureNames = selectedFeatureNames;

fprintf('\nSelected input variables:\n');

disp(selectedFeatureNames');

fprintf('Number of selected variables: %d\n', ...
    size(XTrain,2));

SelectedFeaturesTable = table( ...
    selectedFeatureNames', ...
    selectedColumns', ...
    'VariableNames', ...
    {'Selected_Feature','Original_Column'});

writetable(SelectedFeaturesTable, ...
    'SVR_Selected_Features_3Inputs.xlsx');

%% 10. Three-input SVR Hyperparameter Optimization

Results3 = nan(nCombinations,18);

combination = 0;

fprintf('\nStarting three-input SVR optimization...\n');

for b = 1:nBox

    for s = 1:nScale

        for e = 1:nEpsilon

            combination = combination+1;

            Box = boxValues(b);
            KernelScale = kernelScaleValues(s);
            Epsilon = epsilonValues(e);

            R_Fold = nan(K,1);
            R2_Fold = nan(K,1);
            RMSE_Fold = nan(K,1);
            MAE_Fold = nan(K,1);
            MAPE_Fold = nan(K,1);

            Ycv = nan(size(YTrain));

            for k = 1:K

                valIdx = foldID == k;
                trIdx = ~valIdx;

                Xtr = XTrain(trIdx,:);
                Ytr = YTrain(trIdx);

                Xval = XTrain(valIdx,:);
                Yval = YTrain(valIdx);

                % Normalize using training fold only
                [XtrN,xMinCV,xMaxCV] = ...
                    normalizeMinusOneOne(Xtr);

                XvalN = scaleMinusOneOne( ...
                    Xval,xMinCV,xMaxCV);

                [YtrN,yMinCV,yMaxCV] = ...
                    normalizeMinusOneOne(Ytr);

                model = fitrsvm( ...
                    XtrN,YtrN, ...
                    'KernelFunction','gaussian', ...
                    'KernelScale',KernelScale, ...
                    'BoxConstraint',Box, ...
                    'Epsilon',Epsilon, ...
                    'Standardize',false);

                predN = predict(model,XvalN);

                pred = inverseMinusOneOne( ...
                    predN,yMinCV,yMaxCV);

                Ycv(valIdx) = pred;

                M = calculateMetrics(Yval,pred);

                R_Fold(k) = M.R;
                R2_Fold(k) = M.R2;
                RMSE_Fold(k) = M.RMSE;
                MAE_Fold(k) = M.MAE;
                MAPE_Fold(k) = M.MAPE;

            end

            % Pooled OOF metrics
            OOF = calculateMetrics(YTrain,Ycv);

            Results3(combination,:) = [ ...
                Box,KernelScale,Epsilon, ...
                mean(R_Fold,'omitnan'), ...
                std(R_Fold,0,'omitnan'), ...
                mean(R2_Fold,'omitnan'), ...
                std(R2_Fold,0,'omitnan'), ...
                mean(RMSE_Fold,'omitnan'), ...
                std(RMSE_Fold,0,'omitnan'), ...
                mean(MAE_Fold,'omitnan'), ...
                std(MAE_Fold,0,'omitnan'), ...
                mean(MAPE_Fold,'omitnan'), ...
                std(MAPE_Fold,0,'omitnan'), ...
                OOF.R, ...
                OOF.R2, ...
                OOF.RMSE, ...
                OOF.MAE, ...
                OOF.MAPE];

            fprintf(['Three-input combination %d/%d | ' ...
                'OOF RMSE = %.6f\n'], ...
                combination,nCombinations,OOF.RMSE);

        end
    end
end

ResultTable = array2table( ...
    Results3, ...
    'VariableNames',{ ...
    'BoxConstraint','KernelScale','Epsilon', ...
    'R_Mean','R_SD', ...
    'R2_Mean','R2_SD', ...
    'RMSE_Mean','RMSE_SD', ...
    'MAE_Mean','MAE_SD', ...
    'MAPE_Mean','MAPE_SD', ...
    'OOF_R','OOF_R2','OOF_RMSE','OOF_MAE','OOF_MAPE'});

ResultTable = sortrows( ...
    ResultTable,'OOF_RMSE','ascend');

writetable(ResultTable, ...
    'SVR_Three_Input_Hyperparameter_Results.xlsx');

disp(ResultTable(1:min(10,height(ResultTable)),:));

%% 11. Select Optimal Three-input SVR Parameters

Best = ResultTable(1,:);

bestBox = Best.BoxConstraint;
bestKernelScale = Best.KernelScale;
bestEpsilon = Best.Epsilon;

fprintf('\n========================================\n');
fprintf('OPTIMAL THREE-INPUT SVR PARAMETERS\n');
fprintf('========================================\n');

fprintf('BoxConstraint = %.4f\n',bestBox);
fprintf('KernelScale   = %.4f\n',bestKernelScale);
fprintf('Epsilon       = %.4f\n',bestEpsilon);

fprintf('Best pooled OOF RMSE = %.6f\n',Best.OOF_RMSE);

%% 12. Train Final SVR Using All Training Data

[XTrainN,xMin,xMax] = ...
    normalizeMinusOneOne(XTrain);

XTestN = scaleMinusOneOne( ...
    XTest,xMin,xMax);

[YTrainN,yMin,yMax] = ...
    normalizeMinusOneOne(YTrain);

FinalSVR = fitrsvm( ...
    XTrainN,YTrainN, ...
    'KernelFunction','gaussian', ...
    'KernelScale',bestKernelScale, ...
    'BoxConstraint',bestBox, ...
    'Epsilon',bestEpsilon, ...
    'Standardize',false);

%% 13. Training and Independent Test Predictions

predTrainN = predict(FinalSVR,XTrainN);

predTestN = predict(FinalSVR,XTestN);

predTrain = inverseMinusOneOne( ...
    predTrainN,yMin,yMax);

predTest = inverseMinusOneOne( ...
    predTestN,yMin,yMax);

%% 14. Best-model OOF Predictions Using Optimal Parameters

YcvBest = nan(size(YTrain));

R_Fold = nan(K,1);
R2_Fold = nan(K,1);
RMSE_Fold = nan(K,1);
MAE_Fold = nan(K,1);
MAPE_Fold = nan(K,1);

for k = 1:K

    valIdx = foldID == k;
    trIdx = ~valIdx;

    Xtr = XTrain(trIdx,:);
    Ytr = YTrain(trIdx);

    Xval = XTrain(valIdx,:);

    [XtrN,xMinFold,xMaxFold] = ...
        normalizeMinusOneOne(Xtr);

    XvalN = scaleMinusOneOne( ...
        Xval,xMinFold,xMaxFold);

    [YtrN,yMinFold,yMaxFold] = ...
        normalizeMinusOneOne(Ytr);

    CVModel = fitrsvm( ...
        XtrN,YtrN, ...
        'KernelFunction','gaussian', ...
        'KernelScale',bestKernelScale, ...
        'BoxConstraint',bestBox, ...
        'Epsilon',bestEpsilon, ...
        'Standardize',false);

    predN = predict(CVModel,XvalN);

    pred = inverseMinusOneOne( ...
        predN,yMinFold,yMaxFold);

    YcvBest(valIdx) = pred;

    M = calculateMetrics(YTrain(valIdx),pred);

    R_Fold(k) = M.R;
    R2_Fold(k) = M.R2;
    RMSE_Fold(k) = M.RMSE;
    MAE_Fold(k) = M.MAE;
    MAPE_Fold(k) = M.MAPE;

end

%% 15. Final Performance Metrics

MTrain = calculateMetrics(YTrain,predTrain);

MCV = calculateMetrics(YTrain,YcvBest);

MTest = calculateMetrics(YTest,predTest);

Dataset = { ...
    'Training'; ...
    'Cross-validation OOF'; ...
    'Independent testing'};

Performance = table( ...
    Dataset, ...
    [MTrain.R;MCV.R;MTest.R], ...
    [MTrain.R2;MCV.R2;MTest.R2], ...
    [MTrain.RMSE;MCV.RMSE;MTest.RMSE], ...
    [MTrain.MAE;MCV.MAE;MTest.MAE], ...
    [MTrain.MAPE;MCV.MAPE;MTest.MAPE], ...
    'VariableNames',{ ...
    'Dataset','R','R2','RMSE','MAE','MAPE'});

fprintf('\n========================================\n');
fprintf('Final Three-input SVR Performance\n');
fprintf('========================================\n');

disp(Performance);

writetable(Performance,'SVR_Performance.xlsx');

%% 16. CV Mean and Standard Deviation

CVSummary = table( ...
    {'R';'R2';'RMSE';'MAE';'MAPE'}, ...
    [mean(R_Fold,'omitnan'); ...
     mean(R2_Fold,'omitnan'); ...
     mean(RMSE_Fold,'omitnan'); ...
     mean(MAE_Fold,'omitnan'); ...
     mean(MAPE_Fold,'omitnan')], ...
    [std(R_Fold,0,'omitnan'); ...
     std(R2_Fold,0,'omitnan'); ...
     std(RMSE_Fold,0,'omitnan'); ...
     std(MAE_Fold,0,'omitnan'); ...
     std(MAPE_Fold,0,'omitnan')], ...
    'VariableNames',{'Metric','Mean','SD'});

disp(CVSummary);

writetable(CVSummary,'SVR_CV_Mean_SD.xlsx');

%% 17. Save Predictions

TrainTable = table( ...
    StationTrain, ...
    YTrain, ...
    predTrain, ...
    YTrain-predTrain, ...
    'VariableNames',{ ...
    'Station','Actual_ROP','Predicted_ROP','Residual'});

CVTable = table( ...
    StationTrain, ...
    YTrain, ...
    YcvBest, ...
    YTrain-YcvBest, ...
    'VariableNames',{ ...
    'Station','Actual_ROP','Predicted_ROP','Residual'});

TestTable = table( ...
    StationTest, ...
    YTest, ...
    predTest, ...
    YTest-predTest, ...
    'VariableNames',{ ...
    'Station','Actual_ROP','Predicted_ROP','Residual'});

writetable(TrainTable,'SVR_Training_Predictions.xlsx');

writetable(CVTable,'SVR_CV_Predictions.xlsx');

writetable(TestTable,'SVR_Test_Predictions.xlsx');

%% 18. Regression Plots

plotRegressionResult( ...
    YTrain,predTrain,'SVR Training');

plotRegressionResult( ...
    YTrain,YcvBest,'SVR Cross-validation OOF');

plotRegressionResult( ...
    YTest,predTest,'SVR Independent Testing');

YAll = [YTrain;YTest];

PredAll = [predTrain;predTest];

plotRegressionResult( ...
    YAll,PredAll,'SVR All Data (Training + Testing)');

%% 19. Residual Plot for Independent Test Data
% Residuals versus Station

TestResiduals = YTest-predTest;

figure;

scatter(StationTest,TestResiduals,45,'filled');

hold on;

yline(0,'k--','LineWidth',1.5);

xlabel('Station');

ylabel('Residual (m/h)');

title('SVR Independent Test Residuals versus Station');

grid on;

%% 20. Save All-data Predictions

AllDataTable = table( ...
    [StationTrain;StationTest], ...
    YAll, ...
    PredAll, ...
    YAll-PredAll, ...
    'VariableNames',{ ...
    'Station','Actual_ROP','Predicted_ROP','Residual'});

writetable(AllDataTable, ...
    'SVR_All_Data_Predictions.xlsx');

%% 21. Save Final Model and Analysis Information

save('SVR_Final_Model.mat', ...
    'FinalSVR', ...
    'bestBox', ...
    'bestKernelScale', ...
    'bestEpsilon', ...
    'xMin','xMax','yMin','yMax', ...
    'selectedColumns', ...
    'selectedFeatureNames', ...
    'bestBox5', ...
    'bestKernelScale5', ...
    'bestEpsilon5', ...
    'bestOOFRMSE5');

save('SVR_Final_Analysis_Data.mat', ...
    'trainIdx', ...
    'testIdx', ...
    'foldID', ...
    'StationTrain', ...
    'StationTest', ...
    'YTrain', ...
    'YTest', ...
    'selectedColumns', ...
    'selectedFeatureNames', ...
    'SVRImportance5', ...
    'CorrelationMatrix', ...
    'Performance', ...
    'CVSummary');

fprintf('\n========================================\n');
fprintf('SVR analysis completed successfully.\n');

fprintf('Selected original X columns: 3, 4, 5\n');
fprintf('Selected inputs: PSI, DPW, Alpha\n');

fprintf('Optimal BoxConstraint: %.4f\n',bestBox);
fprintf('Optimal KernelScale: %.4f\n',bestKernelScale);
fprintf('Optimal Epsilon: %.4f\n',bestEpsilon);

fprintf('========================================\n');

%% =========================================================
% LOCAL FUNCTIONS
%% =========================================================

function [Xn,xMin,xMax] = normalizeMinusOneOne(X)

    xMin = min(X,[],1);
    xMax = max(X,[],1);

    rangeX = xMax-xMin;

    constant = rangeX == 0;

    rangeX(constant) = 1;

    Xn = 2*(X-xMin)./rangeX-1;

    Xn(:,constant) = 0;

end

function Xn = scaleMinusOneOne(X,xMin,xMax)

    rangeX = xMax-xMin;

    constant = rangeX == 0;

    rangeX(constant) = 1;

    Xn = 2*(X-xMin)./rangeX-1;

    Xn(:,constant) = 0;

end

function X = inverseMinusOneOne(Xn,xMin,xMax)

    X = (Xn+1).*(xMax-xMin)/2+xMin;

end

function M = calculateMetrics(Y,Ypred)

    Y = Y(:);
    Ypred = Ypred(:);

    if numel(Y) ~= numel(Ypred)

        error('Actual and predicted values have different lengths.');

    end

    e = Y-Ypred;

    M.RMSE = sqrt(mean(e.^2));

    M.MAE = mean(abs(e));

    SSres = sum(e.^2);

    SStot = sum((Y-mean(Y)).^2);

    if SStot > eps

        M.R2 = 1-SSres/SStot;

    else

        M.R2 = NaN;

    end

    if std(Y)>0 && std(Ypred)>0

        C = corrcoef(Y,Ypred);

        M.R = C(1,2);

    else

        M.R = NaN;

    end

    nz = abs(Y)>eps;

    if any(nz)

        M.MAPE = 100*mean(abs(e(nz)./Y(nz)));

    else

        M.MAPE = NaN;

    end

end

function plotRegressionResult(Y,Ypred,plotTitle)

    figure;

    scatter(Y,Ypred,40,'filled');

    hold on;

    lims = [min([Y;Ypred]),max([Y;Ypred])];

    plot(lims,lims,'k--','LineWidth',1.5);

    if numel(Y)>1 && std(Y)>0

        p = polyfit(Y,Ypred,1);

        plot(lims,polyval(p,lims),'r-','LineWidth',1.5);

    end

    M = calculateMetrics(Y,Ypred);

    xlabel('Measured ROP (m/h)');

    ylabel('Predicted ROP (m/h)');

    title(sprintf('%s | R = %.3f | R^2 = %.3f', ...
        plotTitle,M.R,M.R2));

    legend( ...
        'Predictions', ...
        '1:1 line', ...
        'Linear fit', ...
        'Location','best');

    grid on;

    axis square;

end