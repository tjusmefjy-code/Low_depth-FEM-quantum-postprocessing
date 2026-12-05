function [face_edge_length,isRegularTetrahedron] = isPositiveTetrahedron(vertices)
% 判断给定的四面体顶点是否构成正四面体
% vertices: 四面体顶点的矩阵，大小为 4x3
 
face_def = [1 2 3;
            1 2 4;
            1 3 4;
            2 3 4];
        
edge_surface_def = [1 2;
                    1 3;
                    2 3];

if size(vertices, 1) ~= 4 || size(vertices, 2) ~= 3
    error('The vertex matrix must be a 4x3 array.');
end
 
% 计算边的长度
% [1 2; 1 3; 1 4; 2 3; 2 4; 3 4]
edgeLengths = zeros(6, 1);
    edgeIdx = 1;
    for i = 1:3
        for j = i+1:4
            edgeLengths(edgeIdx) = norm(vertices(i,:) - vertices(j,:));
            edgeIdx = edgeIdx + 1;
        end
    end
 
 face_edge_length = [edgeLengths(1),edgeLengths(2),edgeLengths(4);
                     edgeLengths(1),edgeLengths(3),edgeLengths(5);
                     edgeLengths(2),edgeLengths(3),edgeLengths(6);
                     edgeLengths(4),edgeLengths(5),edgeLengths(6);];

 % 判断四个面的长度是否相等
    isRegularLengths = all(edgeLengths == edgeLengths(1));

    % 计算四个面的法向量
    normals = zeros(4, 3);
    for i = 1:4
        % 取三个不在同一条边上的顶点
        idx = mod(i + [0 1 2], 4) + 1;
        v1 = vertices(idx(2), :) - vertices(idx(1), :);
        v2 = vertices(idx(3), :) - vertices(idx(1), :);
        normals(i, :) = cross(v1, v2);
    end

    % 判断法向量是否相互垂直
    isOrthogonalNormals = all((normals*normals(1,:).') < 1e-10);

    % 判断是否为正四面体
    isRegularTetrahedron = isRegularLengths && isOrthogonalNormals;
 
end