%% =========================================================================
% Fig. 5(b)
% Magnetic-field magnitude distribution near the OPM array
%
% COMSOL data:
%   y = 0 cut plane
%   theta_ax = 5 deg
%   phi = 20 deg
%
% Original COMSOL-coordinate plotting window:
%   z = [0.36, 0.76] m
%   x = [-0.15, 0.15] m
%
% Display coordinates:
%   Origin = center of the OPM semicircle
%
%   z_local = z - z_center
%   x_local = x - x_center
%
% Displayed coordinate ranges:
%   z_local = [-19, 21] cm
%   x_local = [-15, 15] cm
%
% IMPORTANT:
%   Axis titles and colorbar title are intentionally omitted.
%   Numerical tick labels are retained.
%   Text labels will be added later in Adobe Illustrator.
%
% Outputs:
%   PDF / SVG / PNG / FIG
%% =========================================================================

clear;
clc;
close all;

%% =========================================================================
% 1. Input file and output paths
%% =========================================================================

filePath = 'Fig5b_Bfield_xz_y0_theta5deg_phi20deg.csv';

outputDir = fullfile(pwd, 'figures');

if ~exist(outputDir, 'dir')
    mkdir(outputDir);
end

baseName = 'Fig5b_OPMRegion_MagneticField_Final';

pdfFile = fullfile(outputDir, [baseName, '.pdf']);
svgFile = fullfile(outputDir, [baseName, '.svg']);
pngFile = fullfile(outputDir, [baseName, '.png']);
figFile = fullfile(outputDir, [baseName, '.fig']);

%% =========================================================================
% 2. Physical geometry
%% =========================================================================

% Innermost magnetic-shield dimensions
Rsh1 = 0.43;               % m
Lsh1 = 2.00;               % m

% OPM hemispherical-array geometry
R_sensor = 0.11;           % m

% OPM semicircle center in COMSOL coordinates
z_center = 0.55;           % m
x_center = 0.00;           % m

%% =========================================================================
% 3. Plotting window in original COMSOL coordinates
%% =========================================================================

zMin = 0.36;               % m
zMax = 0.76;               % m

xMin = -0.15;              % m
xMax =  0.15;              % m

% Slightly avoid the magnetic-shield boundary itself
cavityMargin = 0.001;      % 1 mm

%% =========================================================================
% 4. Interpolation settings
%% =========================================================================

% Dense plotting grid.
% This is only used for visualization and does not modify the COMSOL result.

Nz = 700;
Nx = 600;

%% =========================================================================
% 5. Figure style
%% =========================================================================

fontName = 'Arial';

% Tick-number font size
axisFontSize = 10.5;

% Main frame
axisLineWidth = 0.9;

% Magnetic-field contour lines
contourLineWidth = 0.35;

% OPM semicircle
opmLineWidth = 2.2;

% OPM semicircle center marker
centerMarkerSize      = 3.8;
centerMarkerEdgeWidth = 0.75;

% Sparse contours
showContours = true;
nContours = 6;

% Fixed linear color range
% Unit: nT
colorLimits = [1.8, 4.8];

%% =========================================================================
% 6. Read COMSOL-exported CSV
%% =========================================================================

fid = fopen(filePath, 'r');

if fid < 0
    error('Cannot open input file:\n%s', filePath);
end

dataCell = textscan( ...
    fid, ...
    '%f%f%f%f%f%f%f', ...
    'Delimiter', ',', ...
    'CommentStyle', '%', ...
    'CollectOutput', true);

fclose(fid);

data = dataCell{1};

if isempty(data) || size(data,2) < 7
    error('Unexpected COMSOL CSV format.');
end

% Expected columns:
%
% 1: x
% 2: y
% 3: z
% 4: Bx
% 5: By
% 6: Bz
% 7: |B|
%
% Coordinates: m
% Magnetic fields: nT

x    = data(:,1);
y    = data(:,2);
z    = data(:,3);

Bx   = data(:,4);
By   = data(:,5);
Bz   = data(:,6);

Bmag = data(:,7);

%% =========================================================================
% 7. Basic consistency checks
%% =========================================================================

fprintf('\n====================================================\n');
fprintf('COMSOL DATA CHECK\n');
fprintf('====================================================\n');

fprintf('Number of raw data points: %d\n', numel(Bmag));

fprintf('Maximum |y| on cut plane: %.3e m\n', ...
    max(abs(y)));

if max(abs(y)) > 1e-8
    warning('The data may not correspond exactly to the y = 0 plane.');
end

if any(~isfinite(Bmag))
    error('Bmag contains NaN or Inf.');
end

% Verify COMSOL mfnc.normB
BmagCheck = sqrt(Bx.^2 + By.^2 + Bz.^2);

maxMismatch = max(abs(Bmag - BmagCheck));

fprintf('Maximum |B| consistency error: %.6e nT\n', ...
    maxMismatch);

%% =========================================================================
% 8. Retain only data inside the innermost shield cavity
%% =========================================================================

xCavityLimit = Rsh1 - cavityMargin;

zCavityMin = -Lsh1/2 + cavityMargin;
zCavityMax =  Lsh1/2 - cavityMargin;

maskCavity = ...
    abs(x) <= xCavityLimit & ...
    z >= zCavityMin & ...
    z <= zCavityMax;

xCav = x(maskCavity);
zCav = z(maskCavity);
BCav = Bmag(maskCavity);

if isempty(BCav)
    error('No data remain after applying the inner-cavity mask.');
end

fprintf('Inner-cavity FEM points: %d\n', numel(BCav));

%% =========================================================================
% 9. Average duplicate COMSOL coordinates
%% =========================================================================
% COMSOL cut-plane data may contain repeated coordinates at FEM
% domain/boundary interfaces.
%
% Duplicate B values are averaged before interpolation.

coordXZ = round([xCav, zCav], 12);

[coordUnique, ~, groupID] = unique(coordXZ, 'rows');

BUnique = accumarray( ...
    groupID, ...
    BCav, ...
    [], ...
    @mean);

xUnique = coordUnique(:,1);
zUnique = coordUnique(:,2);

fprintf('Unique cavity coordinates: %d\n', numel(BUnique));

%% =========================================================================
% 10. Construct scattered interpolant
%% =========================================================================
% Linear interpolation is used because it is conservative for physical
% finite-element data and avoids spline/cubic overshoot.

F = scatteredInterpolant( ...
    xUnique, ...
    zUnique, ...
    BUnique, ...
    'linear', ...
    'none');

%% =========================================================================
% 11. Build regular plotting grid in original COMSOL coordinates
%% =========================================================================

zq = linspace(zMin, zMax, Nz);
xq = linspace(xMin, xMax, Nx);

[Zq, Xq] = meshgrid(zq, xq);

Bq = F(Xq, Zq);

% Check interpolation coverage
nanFraction = sum(isnan(Bq(:))) / numel(Bq);

fprintf('NaN fraction in plotting window: %.4f %%\n', ...
    100 * nanFraction);

%% =========================================================================
% 12. Field statistics in plotting window
%% =========================================================================

Bvalid = Bq(isfinite(Bq));

fprintf('\n====================================================\n');
fprintf('PLOTTING-WINDOW FIELD STATISTICS\n');
fprintf('====================================================\n');

fprintf('Bmin  = %.4f nT\n', min(Bvalid));
fprintf('Bmax  = %.4f nT\n', max(Bvalid));
fprintf('Bmean = %.4f nT\n', mean(Bvalid));

%% =========================================================================
% 13. Convert DISPLAY coordinates to OPM-centered coordinates in cm
%% =========================================================================
% IMPORTANT:
% All interpolation is performed in the original COMSOL coordinates.
%
% Only the displayed coordinates are translated and converted to cm.

zplot_cm = (zq - z_center) * 100;
xplot_cm = (xq - x_center) * 100;

Zplot_cm = (Zq - z_center) * 100;
Xplot_cm = (Xq - x_center) * 100;

fprintf('\nDisplayed coordinate range:\n');

fprintf('z = [%.1f, %.1f] cm\n', ...
    min(zplot_cm), max(zplot_cm));

fprintf('x = [%.1f, %.1f] cm\n', ...
    min(xplot_cm), max(xplot_cm));

%% =========================================================================
% 14. Generate OPM semicircle
%% =========================================================================
% OPM semicircle opens toward +z.
%
% Original COMSOL geometry:
%
% (z-z_center)^2 + (x-x_center)^2 = R_sensor^2
%
% with z >= z_center.

theta = linspace(-pi/2, pi/2, 600);

xOPM = ...
    x_center + R_sensor .* sin(theta);

zOPM = ...
    z_center + R_sensor .* cos(theta);

% Convert OPM coordinates to local displayed coordinates in cm
xOPM_cm = ...
    (xOPM - x_center) * 100;

zOPM_cm = ...
    (zOPM - z_center) * 100;

% Magnetic field along the semicircle
Bopm = F(xOPM, zOPM);

fprintf('\n====================================================\n');
fprintf('OPM SEMICIRCLE FIELD STATISTICS\n');
fprintf('====================================================\n');

fprintf('Bmin  = %.4f nT\n', ...
    min(Bopm, [], 'omitnan'));

fprintf('Bmax  = %.4f nT\n', ...
    max(Bopm, [], 'omitnan'));

fprintf('Bmean = %.4f nT\n', ...
    mean(Bopm, 'omitnan'));

%% =========================================================================
% 15. Create figure
%% =========================================================================

fig = figure( ...
    'Color', 'w', ...
    'Units', 'centimeters', ...
    'Position', [2, 2, 14.5, 10.5], ...
    'Renderer', 'painters');

ax = axes( ...
    'Parent', fig, ...
    'FontName', fontName, ...
    'FontSize', axisFontSize);

hold(ax, 'on');

%% =========================================================================
% 16. Magnetic-field magnitude background
%% =========================================================================

hImg = imagesc( ...
    ax, ...
    zplot_cm, ...
    xplot_cm, ...
    Bq);

set(ax, 'YDir', 'normal');

% Undefined interpolation regions are transparent
hImg.AlphaData = isfinite(Bq);

% Sequential color map appropriate for a positive scalar magnitude
colormap(ax, parula(256));

% Fixed color limits
clim(ax, colorLimits);

%% =========================================================================
% 17. Sparse contour lines
%% =========================================================================

if showContours

    contourLevels = linspace( ...
        colorLimits(1), ...
        colorLimits(2), ...
        nContours + 2);

    % Remove color-limit endpoints
    contourLevels = contourLevels(2:end-1);

    contour( ...
        ax, ...
        Zplot_cm, ...
        Xplot_cm, ...
        Bq, ...
        contourLevels, ...
        'LineColor', [0.20, 0.20, 0.20], ...
        'LineWidth', contourLineWidth);

end

%% =========================================================================
% 18. Overlay OPM semicircle
%% =========================================================================

plot( ...
    ax, ...
    zOPM_cm, ...
    xOPM_cm, ...
    '-', ...
    'Color', [1, 1, 1], ...
    'LineWidth', opmLineWidth);

%% =========================================================================
% 19. Mark OPM semicircle center
%% =========================================================================
% Small center marker:
% intentionally subtle so that it does not dominate the field map.

plot( ...
    ax, ...
    0, ...
    0, ...
    'o', ...
    'MarkerSize', centerMarkerSize, ...
    'MarkerFaceColor', [1, 1, 1], ...
    'MarkerEdgeColor', [0.12, 0.12, 0.12], ...
    'LineWidth', centerMarkerEdgeWidth);

%% =========================================================================
% 20. Axis limits
%% =========================================================================

zPlotMin_cm = (zMin - z_center) * 100;
zPlotMax_cm = (zMax - z_center) * 100;

xPlotMin_cm = (xMin - x_center) * 100;
xPlotMax_cm = (xMax - x_center) * 100;

xlim(ax, [zPlotMin_cm, zPlotMax_cm]);
ylim(ax, [xPlotMin_cm, xPlotMax_cm]);

% Preserve physical geometry:
% 1 cm in the horizontal direction corresponds to 1 cm vertically.
axis(ax, 'equal');

%% =========================================================================
% 21. NO axis titles
%% =========================================================================
% Axis titles are intentionally omitted for subsequent Adobe Illustrator
% annotation.
%
% Numerical tick labels remain visible.

xlabel(ax, '');
ylabel(ax, '');

%% =========================================================================
% 22. Axis ticks and styling
%% =========================================================================

xticks(ax, -15:5:20);
yticks(ax, -15:5:15);

set( ...
    ax, ...
    'FontName', fontName, ...
    'FontSize', axisFontSize, ...
    'FontWeight', 'normal', ...
    'LineWidth', axisLineWidth, ...
    'TickDir', 'out', ...
    'TickLength', [0.012, 0.012], ...
    'XMinorTick', 'off', ...
    'YMinorTick', 'off', ...
    'Box', 'off', ...
    'Layer', 'top');

%% =========================================================================
% 23. Add top and right black frame manually
%% =========================================================================
% MATLAB's Box is OFF to prevent top/right tick marks.
%
% Top and right borders are manually drawn so that:
%
%   - ticks appear only on left and bottom;
%   - a complete four-sided black frame remains;
%   - all four borders have the same line width.

xl = xlim(ax);
yl = ylim(ax);

% Top border
plot( ...
    ax, ...
    xl, ...
    [yl(2), yl(2)], ...
    '-', ...
    'Color', [0, 0, 0], ...
    'LineWidth', axisLineWidth, ...
    'Clipping', 'off');

% Right border
plot( ...
    ax, ...
    [xl(2), xl(2)], ...
    yl, ...
    '-', ...
    'Color', [0, 0, 0], ...
    'LineWidth', axisLineWidth, ...
    'Clipping', 'off');

%% =========================================================================
% 24. Colorbar
%% =========================================================================

cb = colorbar(ax);

cb.FontName = fontName;
cb.FontSize = axisFontSize;
cb.FontWeight = 'normal';

cb.LineWidth = axisLineWidth;

% Tick marks point outside the color strip
cb.TickDirection = 'out';

% Numerical colorbar ticks remain visible
cb.Ticks = [ ...
    2.0, ...
    2.5, ...
    3.0, ...
    3.5, ...
    4.0, ...
    4.5];

%% =========================================================================
% 25. NO colorbar title
%% =========================================================================
% The title will be added manually in Adobe Illustrator.

ylabel(cb, '');

%% =========================================================================
% 26. Final graphical cleanup
%% =========================================================================

grid(ax, 'off');
title(ax, '');

set(fig, 'Color', 'w');
set(ax, 'Color', 'w');

%% =========================================================================
% 27. Export
%% =========================================================================
% PDF / SVG:
% used for Adobe Illustrator editing.
%
% PNG:
% high-resolution preview / raster output.
%
% FIG:
% editable MATLAB figure.

% -------------------------------------------------------------------------
% PDF
% -------------------------------------------------------------------------
exportgraphics( ...
    fig, ...
    pdfFile, ...
    'ContentType', 'vector');

% -------------------------------------------------------------------------
% SVG
% -------------------------------------------------------------------------
try

    exportgraphics( ...
        fig, ...
        svgFile, ...
        'ContentType', 'vector');

catch

    print( ...
        fig, ...
        svgFile, ...
        '-dsvg', ...
        '-painters');

end

% -------------------------------------------------------------------------
% PNG, 600 dpi
% -------------------------------------------------------------------------
exportgraphics( ...
    fig, ...
    pngFile, ...
    'Resolution', 600);

% -------------------------------------------------------------------------
% Editable MATLAB figure
% -------------------------------------------------------------------------
savefig(fig, figFile);

fprintf('\n====================================================\n');
fprintf('EXPORT COMPLETED\n');
fprintf('====================================================\n');

fprintf('PDF : %s\n', pdfFile);
fprintf('SVG : %s\n', svgFile);
fprintf('PNG : %s\n', pngFile);
fprintf('FIG : %s\n', figFile);