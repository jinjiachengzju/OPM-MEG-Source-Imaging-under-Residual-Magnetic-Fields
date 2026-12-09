% ==========================================
% 1. 数据导入
% ==========================================
% 请确保 Python 脚本生成的 CSV 文件位于此路径下
filePath = '04_simulation_results_Bres0to20_step1_Gzz10_fixed_LCMV_centroid_M128_K500_LinearTrueGT_AlgebraicSteadyState_DynamicHWHM_LongFilter12s_Center6s_Noise15fTperSqrtHz.csv';

if ~exist(filePath, 'file')
    error('找不到数据文件，请检查路径是否正确：\n%s', filePath);
end

data = readtable(filePath);

% ==========================================
% 1.1 固定剩磁梯度条件
% ==========================================
% 当前预备实验固定 Gzz = 20 nT/m，仅扫描 B_res = 0~8 nT
targetGzz = 10;   % 固定剩磁梯度，单位 nT/m

idx = abs(data.GZZ_grad_nT_per_m - targetGzz) < 1e-9;
data = data(idx, :);

if isempty(data)
    error('当前 CSV 中没有找到 GZZ_grad_nT_per_m = %.2f nT/m 的数据。', targetGzz);
end

% 按剩磁大小排序，保证阴影区域和曲线绘制正确
data = sortrows(data, 'B_res_nT');

% 提取横坐标：剩磁大小，单位 nT
B_axis = data.B_res_nT;

% ==========================================
% 1.2 提取定位误差数据，并将单位从 mm 转换为 cm
% ==========================================
% 当前结果文件使用 centroid localization error
mu_ideal = data.LE_centroid_ideal / 10;
mu_gain  = data.LE_centroid_gain  / 10;
mu_true  = data.LE_centroid_true  / 10;

sd_ideal = data.STD_centroid_ideal / 10;
sd_gain  = data.STD_centroid_gain  / 10;
sd_true  = data.STD_centroid_true  / 10;

% ==========================================
% 2. 绘图环境初始化
% ==========================================
figure('Color', [1 1 1], 'Position', [150, 150, 850, 550]);
hold on;
grid on;
set(gca, 'GridLineStyle', ':', 'GridAlpha', 0.6);

% 定义学术配色
color_1 = [217, 83, 25] / 255;   % Model 1: 橙红色
color_2 = [237, 177, 32] / 255;  % Model 2: 琥珀金
color_3 = [0, 114, 189] / 255;   % Model 3: 经典蓝

% ==========================================
% 3. 绘制误差阴影带
% ==========================================
X_patch = [B_axis; flipud(B_axis)];

fill(X_patch, [mu_ideal + sd_ideal; flipud(max(0, mu_ideal - sd_ideal))], ...
    color_1, 'FaceAlpha', 0.15, 'EdgeColor', 'none', 'HandleVisibility', 'off');

fill(X_patch, [mu_gain + sd_gain; flipud(max(0, mu_gain - sd_gain))], ...
    color_2, 'FaceAlpha', 0.15, 'EdgeColor', 'none', 'HandleVisibility', 'off');

fill(X_patch, [mu_true + sd_true; flipud(max(0, mu_true - sd_true))], ...
    color_3, 'FaceAlpha', 0.15, 'EdgeColor', 'none', 'HandleVisibility', 'off');

% ==========================================
% 4. 绘制中心均值主曲线
% ==========================================
% B_res 步长为 0.2 nT，共 41 个点；每隔 2 个点显示一个 marker
markerIndices = 1:1:length(B_axis);

p1 = plot(B_axis, mu_ideal, '-o', 'LineWidth', 2.5, 'Color', color_1, ...
    'MarkerIndices', markerIndices, ...
    'MarkerSize', 6, ...
    'MarkerFaceColor', color_1, ...
    'MarkerEdgeColor', color_1);

p2 = plot(B_axis, mu_gain, '-s', 'LineWidth', 2.5, 'Color', color_2, ...
    'MarkerIndices', markerIndices, ...
    'MarkerSize', 6, ...
    'MarkerFaceColor', color_2, ...
    'MarkerEdgeColor', color_2);

p3 = plot(B_axis, mu_true, '-d', 'LineWidth', 2.5, 'Color', color_3, ...
    'MarkerIndices', markerIndices, ...
    'MarkerSize', 6, ...
    'MarkerFaceColor', color_3, ...
    'MarkerEdgeColor', color_3);
% ==========================================
% 5. 坐标轴与标题
% ==========================================
xlabel('Residual Magnetic Field Magnitude (nT)', ...
    'FontSize', 13, 'FontName', 'Helvetica', 'FontWeight', 'bold');

ylabel('Localization Error (cm)', ...
    'FontSize', 13, 'FontName', 'Helvetica', 'FontWeight', 'bold');

title(sprintf('LCMV Beamformer Accuracy vs. Residual Field (G_{zz} = %.1f nT/m)', targetGzz), ...
    'FontSize', 15, 'FontWeight', 'bold', 'FontName', 'Helvetica');

% ==========================================
% 6. 坐标轴范围设置
% ==========================================
% 当前预备实验：B_res = 0~8 nT，步长 0.2 nT
xlim([0, 20]);
xticks(0:4:20);

% 根据当前结果，三种模型误差阴影上界最大约为 5.18 cm
% 为保证图像美观和完整显示，设置 y 轴为 0~6 cm
ylim([0, 6]);
yticks(0:1:6);

% ==========================================
% 7. 图例设置
% ==========================================
% 创建仅用于图例显示的虚拟曲线。
% 图例中的文字、线宽和标记大小设置为原来的 1.5 倍，
% 不改变绘图区中实际曲线的外观。

p1_leg = plot(NaN, NaN, '-o', ...
    'LineWidth', 3.75, ...         % 2.5 × 1.5
    'Color', color_1, ...
    'MarkerSize', 9, ...           % 6 × 1.5
    'MarkerFaceColor', color_1, ...
    'MarkerEdgeColor', color_1);

p2_leg = plot(NaN, NaN, '-s', ...
    'LineWidth', 3.75, ...
    'Color', color_2, ...
    'MarkerSize', 9, ...
    'MarkerFaceColor', color_2, ...
    'MarkerEdgeColor', color_2);

p3_leg = plot(NaN, NaN, '-d', ...
    'LineWidth', 3.75, ...
    'Color', color_3, ...
    'MarkerSize', 9, ...
    'MarkerFaceColor', color_3, ...
    'MarkerEdgeColor', color_3);

leg = legend([p1_leg, p2_leg, p3_leg], ...
    {'forward model 1: ideal', ...
     'forward model 2: gain-only', ...
     'forward model 3: true-complete corrected'}, ...
    'Location', 'southeast', ...
    'FontSize', 24, ...            % 16 × 1.5
    'FontName', 'Helvetica');

set(leg, ...
    'Box', 'off', ...
    'Color', 'none');

% 将图例中的线段示例区域调整为原来的约 1.5 倍
if isprop(leg, 'ItemTokenSize')
    leg.ItemTokenSize = [45, 27];
end
% ==========================================
% 8. 坐标轴外观优化
% ==========================================
set(gca, ...
    'LineWidth', 1.5, ...
    'FontSize', 12, ...
    'TickDir', 'out', ...
    'Box', 'on', ...
    'XColor', 'k', ...
    'YColor', 'k');

hold off;

% ==========================================
% 9. 导出 PDF 和 SVG 矢量图
% ==========================================
% 获取原始 CSV 文件所在目录
outputDir = fileparts(filePath);

% 设置输出文件名
pdfFile = fullfile(outputDir, ...
    sprintf('04_localization_error_vs_Bres_Gzz%.0f.pdf', targetGzz));

svgFile = fullfile(outputDir, ...
    sprintf('04_localization_error_vs_Bres_Gzz%.0f.svg', targetGzz));

% 使用矢量渲染器，便于在 Adobe Illustrator 中编辑
set(gcf, 'Renderer', 'painters');
set(gcf, 'InvertHardcopy', 'off');

% 导出 PDF 矢量图
exportgraphics(gcf, pdfFile, ...
    'ContentType', 'vector', ...
    'BackgroundColor', 'white');

% 优先使用 exportgraphics 导出 SVG
% 如果当前 MATLAB 版本不支持 SVG，则自动改用 print
try
    exportgraphics(gcf, svgFile, ...
        'ContentType', 'vector', ...
        'BackgroundColor', 'white');
catch
    print(gcf, svgFile, '-dsvg', '-painters');
end

fprintf('\n绘图结果已保存：\n');
fprintf('PDF：%s\n', pdfFile);
fprintf('SVG：%s\n', svgFile);