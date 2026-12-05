function Store_MatrixMarket_for_Py(Martix_store,filename)
% 获取矩阵的行数和列数  
% Martix_store = AA;
[rows, cols] = size(Martix_store);  

if isreal(Martix_store)
    % 创建Matrix Market格式的banner，指定为实数坐标格式
    banner = '%%MatrixMarket matrix coordinate real general';
else
    % 创建Matrix Market格式的banner，指定为复数坐标格式
    banner = '%%MatrixMarket matrix coordinate complex general';
end

% 打开一个文件用于写入  
% fileID = fopen('A_revalued_512.mtx', 'w'); 
fileID = fopen(filename, 'w'); 
  
% 写入banner  
fprintf(fileID, '%s\n', banner);  

% 写入矩阵的维度  
fprintf(fileID, '%d %d %d\n', rows, cols,nnz(Martix_store));  
  
% 查找非零元素的索引  
[i, j, v] = find(Martix_store);  
 
if isreal(Martix_store)
    % 写入非零元素的实部和虚部
    for k = 1:length(i)
        fprintf(fileID, '%d %d %.16g\n', i(k), j(k), v(k));
    end
else
    % 将复数转换为实部和虚部
    real_part = real(v);
    imag_part = imag(v);

    % 写入非零元素的实部和虚部
    for k = 1:length(i)
        fprintf(fileID, '%d %d %.16g %.16g\n', i(k), j(k), real_part(k), imag_part(k));
    end
end

  
% 关闭文件  
fclose(fileID);