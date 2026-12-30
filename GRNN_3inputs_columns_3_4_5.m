
%% =========================================================
% GRNN MODEL - THREE INPUT VARIABLES
% Training-only Feature Selection
% Group-based 5-Fold Cross-Validation
% Independent Test Evaluation
%
% Initial inputs:
% UCS, BTS, PSI, DPW, Alpha
%
% Final model inputs (original X columns): 3, 4, 5
% PSI, DPW, Alpha
%
% Target:
% ROP (m/h)
%% =========================================================

clc;
clear;
close all;

rng(42);

%% =========================================================
% 1. Load Common Group Split
%% =========================================================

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
   any(~isfinite(YTrain)) || any(~isfinite(YTest))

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

%% =========================================================
% 2. Initial GRNN Spread Optimization
%    Five input variables
%
%    Results are kept in memory only.
%    No Excel file is saved for this stage.
%% =========================================================

spreadValues = [0.05 0.10 0.15 0.20 0.25 0.28 0.30 ...
                0.32 0.34 0.36 0.38 0.40 0.45 0.50];

nSpread = numel(spreadValues);

Results5 = nan(nSpread,16);

for s = 1:nSpread

    spread = spreadValues(s);

    R_Fold = nan(K,1);
    R2_Fold = nan(K,1);
    RMSE_Fold = nan(K,1);
    MAE_Fold = nan(K,1);
    MAPE_Fold = nan(K,1);

    Ycv = nan(size(YTrain));

    for k = 1:K

        valIdx = foldID == k;
        trIdx = ~valIdx;

        Xtr = XTrain_5(trIdx,:);
        Ytr = YTrain(trIdx);

        Xval = XTrain_5(valIdx,:);
        Yval = YTrain(valIdx);

        % Normalize using training fold only
        [XtrN,xMinCV,xMaxCV] = normalizeMinusOneOne(Xtr);

        XvalN = scaleMinusOneOne( ...
            Xval,xMinCV,xMaxCV);

        [YtrN,yMinCV,yMaxCV] = normalizeMinusOneOne(Ytr);

        % Train GRNN
        net = newgrnn(XtrN',YtrN',spread);

        % Validation prediction
        predN = sim(net,XvalN');

        pred = inverseMinusOneOne( ...
            predN',yMinCV,yMaxCV);

        Ycv(valIdx) = pred;

        M = calculateMetrics(Yval,pred);

        R_Fold(k) = M.R;
        R2_Fold(k) = M.R2;
        RMSE_Fold(k) = M.RMSE;
        MAE_Fold(k) = M.MAE;
        MAPE_Fold(k) = M.MAPE;

    end

    % Pooled OOF performance
    OOF = calculateMetrics(YTrain,Ycv);

    Results5(s,:) = [ ...
        spread, ...
        mean(R_Fold,'omitnan'),std(R_Fold,0,'omitnan'), ...
        mean(R2_Fold,'omitnan'),std(R2_Fold,0,'omitnan'), ...
        mean(RMSE_Fold,'omitnan'),std(RMSE_Fold,0,'omitnan'), ...
        mean(MAE_Fold,'omitnan'),std(MAE_Fold,0,'omitnan'), ...
        mean(MAPE_Fold,'omitnan'),std(MAPE_Fold,0,'omitnan'), ...
        OOF.R,OOF.R2,OOF.RMSE,OOF.MAE,OOF.MAPE];

    fprintf('Five-input Spread = %.3f | OOF RMSE = %.6f\n', ...
        spread,OOF.RMSE);

end

% Select best Spread for initial five-input model.
% Column 14 of Results5 corresponds to pooled OOF RMSE.

[~,bestIndex5] = min(Results5(:,14));

bestSpread5 = spreadValues(bestIndex5);

fprintf('\nBest five-input Spread = %.4f\n',bestSpread5);

%% =========================================================
% 3. Training-only OOF Permutation Feature Importance
%% =========================================================

rng(123);

nPerm = 100;
nFeatures = size(XTrain_5,2);

YcvBase = nan(size(YTrain));

PermutedOOF = nan(numel(YTrain),nPerm,nFeatures);

fprintf('\n========================================\n');
fprintf('Training-only Permutation Importance\n');
fprintf('========================================\n');

for k = 1:K

    valIdx = foldID == k;
    trIdx = ~valIdx;

    Xtr = XTrain_5(trIdx,:);
    Ytr = YTrain(trIdx);

    Xval = XTrain_5(valIdx,:);

    % Normalize using training fold only
    [XtrN,xMinCV,xMaxCV] = normalizeMinusOneOne(Xtr);

    XvalN = scaleMinusOneOne( ...
        Xval,xMinCV,xMaxCV);

    [YtrN,yMinCV,yMaxCV] = normalizeMinusOneOne(Ytr);

    % Train model using five input variables
    netCV = newgrnn(XtrN',YtrN',bestSpread5);

    % Baseline OOF prediction
    predBaseN = sim(netCV,XvalN');

    predBase = inverseMinusOneOne( ...
        predBaseN',yMinCV,yMaxCV);

    YcvBase(valIdx) = predBase;

    % Permutation of each feature
    for j = 1:nFeatures

        fprintf('Fold %d | Feature: %s\n', ...
            k,featureNames_5{j});

        for r = 1:nPerm

            XPerm = Xval;

            % Shuffle one feature within validation fold
            randomOrder = randperm(size(Xval,1));

            XPerm(:,j) = Xval(randomOrder,j);

            % Apply training-fold normalization limits
            XPermN = scaleMinusOneOne( ...
                XPerm,xMinCV,xMaxCV);

            % Prediction
            predPermN = sim(netCV,XPermN');

            predPerm = inverseMinusOneOne( ...
                predPermN',yMinCV,yMaxCV);

            PermutedOOF(valIdx,r,j) = predPerm;

        end
    end

end

% Baseline pooled OOF RMSE
BaselineOOF = calculateMetrics(YTrain,YcvBase);

BaselineRMSE = BaselineOOF.RMSE;

% Calculate increase in pooled OOF RMSE
ImportanceValues = nan(nPerm,nFeatures);

for j = 1:nFeatures

    for r = 1:nPerm

        MPerm = calculateMetrics( ...
            YTrain,PermutedOOF(:,r,j));

        ImportanceValues(r,j) = ...
            MPerm.RMSE-BaselineRMSE;

    end

end

% Mean and SD
ImportanceMean = mean(ImportanceValues,1,'omitnan')';

ImportanceSD = std( ...
    ImportanceValues,0,1,'omitnan')';

RelativeImportance = ...
    100*ImportanceMean/BaselineRMSE;

GRNNImportance = table( ...
    featureNames_5', ...
    ImportanceMean, ...
    ImportanceSD, ...
    RelativeImportance, ...
    'VariableNames',{ ...
    'Variable', ...
    'Permutation_Importance', ...
    'SD', ...
    'Relative_Importance_Percent'});

GRNNImportance = sortrows( ...
    GRNNImportance, ...
    'Permutation_Importance','descend');

disp('Training-only OOF Permutation Importance:');
disp(GRNNImportance);

writetable(GRNNImportance, ...
    'GRNN_Training_OOF_Permutation_Importance.xlsx');

writematrix(ImportanceValues, ...
    'GRNN_Training_OOF_Permutation_Raw.xlsx');

%% =========================================================
% 4. Pearson Correlation Matrix
%    Training Data Only
%% =========================================================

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
    'GRNN_Training_Pearson_Correlation.xlsx', ...
    'WriteRowNames',true);

% Plot correlation matrix
figure;

heatmap(CorrelationNames, ...
    CorrelationNames,CorrelationMatrix);

title('Pearson Correlation Matrix - Training Data');

%% =========================================================
% 5. Plot Training-only Permutation Importance
%% =========================================================

figure;

bar(GRNNImportance.Permutation_Importance);

hold on;

errorbar( ...
    1:height(GRNNImportance), ...
    GRNNImportance.Permutation_Importance, ...
    GRNNImportance.SD, ...
    'k.','LineWidth',1.2);

set(gca,'XTick',1:height(GRNNImportance), ...
    'XTickLabel',GRNNImportance.Variable);

xtickangle(30);

ylabel('Increase in Pooled OOF RMSE (m/h)');
xlabel('Input Variables');

title('GRNN Permutation Importance Based on Training Data');

grid on;

%% =========================================================
% 6. Select Three Input Variables
%% =========================================================

% Selection is based on the training-only analysis.
% Retained variables:
% PSI, DPW and Alpha.

selectedColumns = [3 4 5];

selectedFeatureNames = featureNames_5(selectedColumns);

if size(XTrain_5,2) ~= 5 || ...
        any(selectedColumns > size(XTrain_5,2))

    error('The requested input columns [3 4 5] are not available.');

end

if ~isequal(selectedFeatureNames, ...
        {'PSI','DPW','Alpha'})

    error(['Column mapping mismatch. Expected columns 3, 4, 5 ' ...
           'to represent PSI, DPW and Alpha.']);

end

% Extract selected input variables
XTrain = XTrain_5(:,selectedColumns);
XTest = XTest_5(:,selectedColumns);

featureNames = selectedFeatureNames;

fprintf('\n========================================\n');
fprintf('Selected input variables\n');
fprintf('========================================\n');

disp(selectedFeatureNames');

fprintf('Number of selected variables: %d\n', ...
    size(XTrain,2));

% Save selected feature information
SelectedFeaturesTable = table( ...
    selectedFeatureNames',selectedColumns', ...
    'VariableNames',{'Selected_Feature','Original_Column'});

writetable(SelectedFeaturesTable, ...
    'GRNN_Selected_Features_3Inputs.xlsx');

%% =========================================================
% 7. GRNN Spread Optimization
%    Selected Three Input Variables
%% =========================================================

Results3 = nan(nSpread,16);

for s = 1:nSpread

    spread = spreadValues(s);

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
        [XtrN,xMinCV,xMaxCV] = normalizeMinusOneOne(Xtr);

        XvalN = scaleMinusOneOne( ...
            Xval,xMinCV,xMaxCV);

        [YtrN,yMinCV,yMaxCV] = normalizeMinusOneOne(Ytr);

        % Train three-input GRNN
        net = newgrnn(XtrN',YtrN',spread);

        % Validation prediction
        predN = sim(net,XvalN');

        pred = inverseMinusOneOne( ...
            predN',yMinCV,yMaxCV);

        Ycv(valIdx) = pred;

        M = calculateMetrics(Yval,pred);

        R_Fold(k) = M.R;
        R2_Fold(k) = M.R2;
        RMSE_Fold(k) = M.RMSE;
        MAE_Fold(k) = M.MAE;
        MAPE_Fold(k) = M.MAPE;

    end

    % Pooled OOF performance
    OOF = calculateMetrics(YTrain,Ycv);

    Results3(s,:) = [ ...
        spread, ...
        mean(R_Fold,'omitnan'),std(R_Fold,0,'omitnan'), ...
        mean(R2_Fold,'omitnan'),std(R2_Fold,0,'omitnan'), ...
        mean(RMSE_Fold,'omitnan'),std(RMSE_Fold,0,'omitnan'), ...
        mean(MAE_Fold,'omitnan'),std(MAE_Fold,0,'omitnan'), ...
        mean(MAPE_Fold,'omitnan'),std(MAPE_Fold,0,'omitnan'), ...
        OOF.R,OOF.R2,OOF.RMSE,OOF.MAE,OOF.MAPE];

    fprintf('Three-input Spread = %.3f | OOF RMSE = %.6f\n', ...
        spread,OOF.RMSE);

end

SpreadResults = array2table(Results3, ...
    'VariableNames',{ ...
    'Spread', ...
    'R_Mean','R_SD', ...
    'R2_Mean','R2_SD', ...
    'RMSE_Mean','RMSE_SD', ...
    'MAE_Mean','MAE_SD', ...
    'MAPE_Mean','MAPE_SD', ...
    'OOF_R','OOF_R2','OOF_RMSE','OOF_MAE','OOF_MAPE'});

writetable(SpreadResults, ...
    'GRNN_Three_Input_Spread_Validation_Results.xlsx');

disp(SpreadResults);

%% =========================================================
% 8. Select Best Spread for Three-input Model
%% =========================================================

[~,bestIndex] = min(SpreadResults.OOF_RMSE);

bestSpread = spreadValues(bestIndex);

fprintf('\n========================================\n');
fprintf('Optimal three-input GRNN Spread = %.4f\n',bestSpread);
fprintf('========================================\n');

%% =========================================================
% 9. Final GRNN Model
%% =========================================================

% Normalize using all training observations
[XTrainN,xMin,xMax] = normalizeMinusOneOne(XTrain);

% Apply training normalization to test data
XTestN = scaleMinusOneOne(XTest,xMin,xMax);

% Normalize target using training observations only
[YTrainN,yMin,yMax] = normalizeMinusOneOne(YTrain);

% Train final GRNN
netFinal = newgrnn(XTrainN',YTrainN',bestSpread);

%% =========================================================
% 10. Training and Independent Test Predictions
%% =========================================================

predTrainN = sim(netFinal,XTrainN');

predTestN = sim(netFinal,XTestN');

predTrain = inverseMinusOneOne( ...
    predTrainN',yMin,yMax);

predTest = inverseMinusOneOne( ...
    predTestN',yMin,yMax);

%% =========================================================
% 11. Best Model OOF Predictions
%% =========================================================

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

    % Fold-specific normalization
    [XtrN,xMinCV,xMaxCV] = normalizeMinusOneOne(Xtr);

    XvalN = scaleMinusOneOne( ...
        Xval,xMinCV,xMaxCV);

    [YtrN,yMinCV,yMaxCV] = normalizeMinusOneOne(Ytr);

    % Train GRNN with optimal Spread
    netCV = newgrnn(XtrN',YtrN',bestSpread);

    % OOF prediction
    predN = sim(netCV,XvalN');

    pred = inverseMinusOneOne( ...
        predN',yMinCV,yMaxCV);

    YcvBest(valIdx) = pred;

    M = calculateMetrics(YTrain(valIdx),pred);

    R_Fold(k) = M.R;
    R2_Fold(k) = M.R2;
    RMSE_Fold(k) = M.RMSE;
    MAE_Fold(k) = M.MAE;
    MAPE_Fold(k) = M.MAPE;

end

%% =========================================================
% 12. Final Performance Metrics
%% =========================================================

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
    'VariableNames', ...
    {'Dataset','R','R2','RMSE','MAE','MAPE'});

fprintf('\n========================================\n');
fprintf('Final Three-input GRNN Performance\n');
fprintf('========================================\n');

disp(Performance);

writetable(Performance, ...
    'GRNN_Performance_3Inputs.xlsx');

%% =========================================================
% 13. CV Mean and Standard Deviation
%% =========================================================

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

writetable(CVSummary, ...
    'GRNN_CV_Mean_SD_3Inputs.xlsx');

%% =========================================================
% 14. Save Predictions
%% =========================================================

TrainTable = table( ...
    StationTrain,YTrain,predTrain, ...
    YTrain-predTrain, ...
    'VariableNames', ...
    {'Station','Actual_ROP','Predicted_ROP','Residual'});

CVTable = table( ...
    StationTrain,YTrain,YcvBest, ...
    YTrain-YcvBest, ...
    'VariableNames', ...
    {'Station','Actual_ROP','Predicted_ROP','Residual'});

TestTable = table( ...
    StationTest,YTest,predTest, ...
    YTest-predTest, ...
    'VariableNames', ...
    {'Station','Actual_ROP','Predicted_ROP','Residual'});

writetable(TrainTable, ...
    'GRNN_Training_Predictions_3Inputs.xlsx');

writetable(CVTable, ...
    'GRNN_CV_Predictions_3Inputs.xlsx');

writetable(TestTable, ...
    'GRNN_Test_Predictions_3Inputs.xlsx');

%% =========================================================
% 15. Regression Plots
%% =========================================================

% Training
plotRegressionResult( ...
    YTrain,predTrain,'GRNN Training');

% Cross-validation OOF
plotRegressionResult( ...
    YTrain,YcvBest,'GRNN Cross-validation OOF');

% Independent testing
plotRegressionResult( ...
    YTest,predTest,'GRNN Independent Testing');

% All observations
YAll = [YTrain;YTest];

PredAll = [predTrain;predTest];

plotRegressionResult( ...
    YAll,PredAll,'GRNN All Data (Training + Testing)');

%% =========================================================
% 16. Residual Plot for Independent Test Data
%     Residuals versus Station
%% =========================================================

TestResiduals = YTest-predTest;

figure;

scatter(StationTest,TestResiduals,45,'filled');

hold on;

yline(0,'k--','LineWidth',1.5);

xlabel('Station');
ylabel('Residual (m/h)');

title('GRNN Independent Test Residuals versus Station');

grid on;

%% =========================================================
% 17. Save All-data Predictions
%% =========================================================

AllDataTable = table( ...
    [StationTrain;StationTest], ...
    YAll,PredAll,YAll-PredAll, ...
    'VariableNames', ...
    {'Station','Actual_ROP','Predicted_ROP','Residual'});

writetable(AllDataTable, ...
    'GRNN_All_Data_Predictions_3Inputs.xlsx');

%% =========================================================
% 18. Save Model and Information
%% =========================================================

save('GRNN_Final_Model_3Inputs.mat', ...
    'netFinal', ...
    'bestSpread', ...
    'xMin','xMax', ...
    'yMin','yMax', ...
    'selectedColumns', ...
    'selectedFeatureNames', ...
    'bestSpread5');

% Save exact data split and Fold assignments
save('GRNN_Final_Analysis_Data_3Inputs.mat', ...
    'trainIdx','testIdx','foldID', ...
    'StationTrain','StationTest', ...
    'YTrain','YTest', ...
    'selectedColumns','selectedFeatureNames');

fprintf('\n========================================\n');
fprintf('GRNN analysis completed successfully.\n');
fprintf('Selected original X columns: 3, 4, 5\n');
fprintf('Selected variables: PSI, DPW, Alpha\n');
fprintf('Optimal Spread: %.4f\n',bestSpread);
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

    legend('Predictions','1:1 line','Linear fit', ...
        'Location','best');

    grid on;

    axis square;

end