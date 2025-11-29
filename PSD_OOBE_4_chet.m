%% 1. 参数设置与初始化
clear; clc; close all;

% === 仿真参数 ===
num_iterations = 10;  % 迭代次数
% =================

% --- 文件保存设置 (服务器模式) ---
% 获取当前时间戳，格式：年月日_时分秒
timestamp = datetime("now");
filename_img = sprintf('PSD_Result_%s.png', timestamp);
filename_fig = sprintf('PSD_Result_%s.fig', timestamp);
filename_data = sprintf('PSD_Data_%s.mat', timestamp);

fprintf('=== 开始仿真 ===\n');
fprintf('结果将保存为: %s\n', filename_data);

f_c = 5e9;    
sub_spacing = 15e3;   
T = 1/sub_spacing;  
M = 512;  
N = 128;   
t_total = N*T;    
f_s = 500e6;   
num_samples = ceil(t_total*f_s); 
t = linspace(0, t_total, num_samples);  

% 初始化 PSD 累加器
pxx_sum_1 = 0;
pxx_sum_2 = 0;
pxx_sum_3 = 0;
pxx_sum_4 = 0;

% 预定义 PSD 参数
nfft = 2^16; % 65536
win_len = 65536*4;
overlap = floor(win_len * 0.05);

fprintf('开始多帧平均仿真 (共 %d 次迭代)...\n', num_iterations);

%% 2. 循环仿真 (Monte Carlo)
for iter = 1:num_iterations
    
    % --- 进度打印 (替代 waitbar) ---
    if mod(iter, max(1, floor(num_iterations/10))) == 0 || iter == 1 || iter == num_iterations
        fprintf('正在进行迭代: %d / %d (%.1f%%)\n', iter, num_iterations, (iter/num_iterations)*100);
    end
    
    % --- A. 符号生成 (每次随机) ---
    numSymbols = M*N;
    qam_symbols = generate_4QAM(numSymbols);
    dd_symbols = reshape(qam_symbols, N, M);  

    % 原始符号
    dd_symbol_orig = dd_symbols;

    % 优化方案1：(0,0)位置设为1，第一列其余为0
    dd_symbols_optimal1 = dd_symbols;
    dd_symbols_optimal1(:,1) = zeros(size(dd_symbols_optimal1(:,1)));
    dd_symbols_optimal1(1, 1) = 1;    

    % 优化方案2：第一列全为0
    dd_symbols_optimal2 = dd_symbols;
    dd_symbols_optimal2(:, 1) = 0;  

    % --- B. 核心处理 (调制) ---
    
    % 生成辛傅里叶变换矩阵
    [U_SFFT, V_SFFT, ~, ~] = sympletic_fourier(N, M);

    % 变换到时频域
    X_tf_orig = U_SFFT * dd_symbol_orig * V_SFFT;
    X_tf_opt1 = U_SFFT * dd_symbols_optimal1 * V_SFFT;
    X_tf_opt2 = U_SFFT * dd_symbols_optimal2 * V_SFFT;

    % 定义发射脉冲 g_tx
    g_tx = zeros(size(t));
    g_tx(t >= 0 & t <= T) = sqrt(1/T);

    % Heisenberg 变换 (OTFS) - 保持频率居中修正
    s_t_otfs_orig = sqrt(1/(N*M)) * Heisenberg_transform(t, g_tx, X_tf_orig, T);
    s_t_otfs_opt1 = sqrt(1/(N*M)) * Heisenberg_transform(t, g_tx, X_tf_opt1, T);
    s_t_otfs_opt2 = sqrt(1/(N*M)) * Heisenberg_transform(t, g_tx, X_tf_opt2, T);

    % ODDM 生成与重采样 - 保持采样率修正
    [s_t_oddm_raw, t_oddm_raw] = generate_ODDM_waveform(dd_symbol_orig, M, N, T, 8, 0.1);
    s_t_oddm = interp1(t_oddm_raw, s_t_oddm_raw, t, 'linear', 0);

    % 取实部
    s_t_otfs_orig = real(s_t_otfs_orig);
    s_t_otfs_opt1 = real(s_t_otfs_opt1);
    s_t_otfs_opt2 = real(s_t_otfs_opt2);
    s_t_oddm = real(s_t_oddm);

    % --- C. 功率归一化 ---
    P_ref = mean(abs(s_t_otfs_orig).^2);
    s_t_otfs_orig = s_t_otfs_orig * sqrt(P_ref/mean(abs(s_t_otfs_orig).^2));
    s_t_otfs_opt1 = s_t_otfs_opt1 * sqrt(P_ref/mean(abs(s_t_otfs_opt1).^2));
    s_t_otfs_opt2 = s_t_otfs_opt2 * sqrt(P_ref/mean(abs(s_t_otfs_opt2).^2));
    s_t_oddm = s_t_oddm * sqrt(P_ref/mean(abs(s_t_oddm).^2));

    % --- D. PSD 计算 (累加) ---
    [pxx_1, f_axis] = pwelch(s_t_otfs_orig, win_len, overlap, nfft, f_s, 'centered');
    [pxx_2, ~] = pwelch(s_t_otfs_opt1, win_len, overlap, nfft, f_s, 'centered');
    [pxx_3, ~] = pwelch(s_t_otfs_opt2, win_len, overlap, nfft, f_s, 'centered');
    [pxx_4, ~] = pwelch(s_t_oddm, win_len, overlap, nfft, f_s, 'centered');
    
    % 累加线性功率谱 (不是 dB)
    pxx_sum_1 = pxx_sum_1 + pxx_1;
    pxx_sum_2 = pxx_sum_2 + pxx_2;
    pxx_sum_3 = pxx_sum_3 + pxx_3;
    pxx_sum_4 = pxx_sum_4 + pxx_4;
end

fprintf('仿真计算完成，正在处理数据...\n');

%% 3. 平均与 dB 转换
% 取平均
pxx_avg_1 = pxx_sum_1 / num_iterations;
pxx_avg_2 = pxx_sum_2 / num_iterations;
pxx_avg_3 = pxx_sum_3 / num_iterations;
pxx_avg_4 = pxx_sum_4 / num_iterations;

% 转换为 dB
pxx_db_1 = 10*log10(pxx_avg_1);
pxx_db_2 = 10*log10(pxx_avg_2);
pxx_db_3 = 10*log10(pxx_avg_3);
pxx_db_4 = 10*log10(pxx_avg_4);

%% 4. 绘图与保存 (服务器模式)

fprintf('正在绘制图形...\n');

% 创建不可见图形 ('Visible', 'off' 是服务器运行的关键)
h_fig = figure('Visible', 'off'); 
set(h_fig, 'Position', [100, 100, 1200, 800]);
set(gca, 'FontSize', 12, 'LineWidth', 1.5);

% 绘图
h1 = plot(f_axis/1e6, pxx_db_1, 'b', 'LineWidth', 2); hold on;
h2 = plot(f_axis/1e6, pxx_db_2, 'r', 'LineWidth', 2);
h3 = plot(f_axis/1e6, pxx_db_3, 'm', 'LineWidth', 1.5); % 如果需要绘制opt2，请取消注释
h4 = plot(f_axis/1e6, pxx_db_4, 'y', 'LineWidth', 2);
hold off;

% 限制 X 轴范围
xlim([-80, 80]); 
ylim([-160, 5]); 

% 标题和坐标轴
title(['PSD Comparison (Iterations: ', num2str(num_iterations), ')']);
xlabel('Frequency (MHz)');
ylabel('PSD (dB/Hz)');
grid on;
box on;

% 图例
legend([h1, h2, h3, h4], ...
    {'OTFS', 'OTFS with Zero', 'OTFS with all zero' 'ODDM'}, ...
    'Location', 'best', 'FontSize', 11);

% --- 保存图片 ---
fprintf('正在保存图片: %s ...\n', filename_img);
% 保存为 PNG (300 DPI)
print(h_fig, filename_img, '-dpng', '-r300'); 

% 保存为 FIG (Matlab 图形文件)
savefig(h_fig, filename_fig);

% 关闭图形句柄
close(h_fig);

%% 5. 保存数据变量
fprintf('正在保存数据: %s ...\n', filename_data);

% 保存关键变量到 .mat 文件
save(filename_data, ...
    'f_axis', ...       % 频率轴
    'pxx_db_1', ...     % 结果数据 1
    'pxx_db_2', ...     % 结果数据 2
    'pxx_db_3', ...     % 结果数据 3 (虽然没画图，但也存下来)
    'pxx_db_4', ...     % 结果数据 4
    'num_iterations', ...
    'N', 'M', 'f_s', 'sub_spacing');

fprintf('=== 所有任务完成 ===\n');


%% 6. 辅助函数

function modulatedSymbols = generate_4QAM(numSymbols)
    dataBits = randi([0 1], numSymbols * 2, 1);
    groupedBits = reshape(dataBits, 2, [])';
    symbolIndices = groupedBits(:,1)*2 + groupedBits(:,2);
    constellation = (1/sqrt(2)) * [
        1 + 1j;   
        -1 + 1j;   
        -1 - 1j;  
        1 - 1j     
        ];
    modulatedSymbols = constellation(symbolIndices + 1);
end

function [U_SFFT, V_SFFT, U_ISFFT, V_ISFFT] = sympletic_fourier(N, M)
    [i_idx, j_idx] = meshgrid(0:N-1, 0:N-1);
    phase_matrix = 2*pi*i_idx.*j_idx/N;
    U_SFFT = exp(1j * phase_matrix);
    U_ISFFT = exp(-1j * phase_matrix);
    
    [i_idx, j_idx] = meshgrid(0:M-1, 0:M-1);
    phase_matrix = -2*pi*i_idx.*j_idx/M;
    V_SFFT = exp(1j * phase_matrix);
    V_ISFFT = exp(-1j * phase_matrix);
end

function s = Heisenberg_transform(t, g_tx, X, T)
    s = zeros(size(t));
    [N, M] = size(X);
    dt = t(2) - t(1);
    
    for n = 1:N
        time_shift = (n-1) * T;
        pulse_indices = find(t >= time_shift & t <= time_shift + T);
        
        if ~isempty(pulse_indices)
            orig_indices = round((t(pulse_indices) - time_shift) / dt) + 1;
            orig_indices = min(orig_indices, length(g_tx)); 
            g_values = g_tx(orig_indices);
            
            % 频率居中修正
            freq = ((0:M-1) - M/2) * (1/T); 
            
            phase_rotation = exp(1j * 2 * pi * freq' * (t(pulse_indices) - time_shift));
            
            s(pulse_indices) = s(pulse_indices) + X(n, :) * phase_rotation .* g_values;
        end
    end
end

function [s_t_oddm, t_oddm] = generate_ODDM_waveform(X, M, N, T, Q, rolloff)
    sps = M; 
    pulse_duration = 2*Q*T/M;
    t_pulse = linspace(-pulse_duration/2, pulse_duration/2, round(pulse_duration * sps * M / T))';
    
    a = rcosdesign(rolloff, 2*Q, sps, 'sqrt');
    a = a / norm(a); 
    
    if length(a) > length(t_pulse)
        a = a(1:length(t_pulse));
    elseif length(a) < length(t_pulse)
        t_pulse = t_pulse(1:length(a));
    end
    
    u_start = -pulse_duration/2;
    u_end = (N-1)*T + pulse_duration/2;
    t_u = linspace(u_start, u_end, round((u_end - u_start) * sps * M / T));
    u = zeros(size(t_u));
    
    for n = 0:N-1
        shift = n*T;
        idx_start = find(t_u >= shift - pulse_duration/2, 1);
        idx_end = find(t_u <= shift + pulse_duration/2, 1, 'last');
        
        if isempty(idx_start) || isempty(idx_end)
            continue;
        end
        
        a_interp = interp1(t_pulse, a, t_u(idx_start:idx_end) - shift, 'linear', 0);
        u(idx_start:idx_end) = u(idx_start:idx_end) + a_interp;
    end
    
    total_time = (M-1)*T/M + u_end;
    t_oddm = linspace(0, total_time, round(total_time * sps * M / T));
    s_t_oddm = zeros(size(t_oddm));
    
    for m = 0:M-1
        for n = 0:N-1
            delay = m * T / M;
            phase_term = exp(1j * 2 * pi * n/(N*T) * (t_oddm - delay));
            u_shifted = interp1(t_u, u, t_oddm - delay, 'linear', 0);
            s_t_oddm = s_t_oddm + X(n+1, m+1) * u_shifted .* phase_term;
        end
    end
end
