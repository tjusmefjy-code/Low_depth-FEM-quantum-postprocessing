function Bend_FEM_Conditions_VQA(source_dir, output_dir)
original_dir = pwd;
cleanup = onCleanup(@() cd(original_dir));
addpath(source_dir);
cd(source_dir);
if ~isfolder(output_dir)
    mkdir(output_dir);
end

% profile on
% tStart = tic;
global dofs_global
global dofs_on_ports
global a
global b

mesh_file_ori = 'Rectangle_ridge_size20.msh';

a = 19.05e-3;        
b = 9.524e-3; 


freq_all = 22e9;

% Edge definition, see Page 19, Chapter 8 in the FEM Book
edge_def = [1 2;
            1 3;
            1 4;
            2 3;
            2 4;
            3 4];
face_def = [1 2 3;
            1 2 4;
            1 3 4;
            2 3 4];
        
edge_surface_def = [1 2;
                    1 3;
                    2 3];
face_surface_def = [1 2 3];        

dofs_per_cell = 20;
dofs_per_face = 8;


str = ['Initializing ...'];
disp(str); 
tic;
% Read in the mesh, grab useful information from the mesh file
% [Nodes, Nodes_old, vFaces, vCells, nNodes, nFaces, n_cells] = Mesh_3D_six_ridge_waveguide_rbf(w_new, w_old, mesh_file_ori, mesh_file_change);
[Nodes, vFaces, vCells, nNodes, nFaces, n_cells, Lines_group, Lines_boundary, ...
    Faces_group, Faces_boundary, File_head, File_bot] = ReadMesh3D_tetra_p1_rev(mesh_file_ori);
% [Nodes, vFaces, vCells, nNodes, nFaces, n_cells] = ReadMesh3D_Tetra_v1(mesh_file_ori);

% Determine the vertex indices and the sign for each dof, find the dof global indices for each cell 
[dofs_global, cell_dofs_global_indices, boundaryFace_dofs_global_indices, Cells_local_DOF_on_Wall, Faces_local_DOF_on_Wall, dofs_on_wall, dofs_on_ports] = DOF_generator_tetra_p1(nNodes, vCells, vFaces);

diff_2power = 2^(ceil(log2(dofs_global))) - dofs_global;

lines_dofs_global_indices = unique(reshape(cell_dofs_global_indices(:,1:12),[],1));
faces_dofs_global_indices = unique(reshape(cell_dofs_global_indices(:,13:end),[],1));

cell_dofs_global_indices_resort = [lines_dofs_global_indices;faces_dofs_global_indices];
lines_dofs_num = size(lines_dofs_global_indices,1);
faces_dofs_num = size(faces_dofs_global_indices,1);


% 寻找解中自由度为0的索引，构建约束。
dofs_global_on_wall = zeros(dofs_global,1);
dofs_global_on_wall(dofs_on_wall) = 1;
dofs_global_on_wall_resort = dofs_global_on_wall(cell_dofs_global_indices_resort);


% Initialize the cells
for n = n_cells:-1:1
    FEM_cells(n).index = n;
    for i = 1:4
        FEM_cells(n).vertices(i,:) = Nodes(vCells(FEM_cells(n).index,i),:);
    end
    FEM_cells(n).vIndices = vCells(n,:);
    for i = 1:6
        FEM_cells(n).l_e(i,1) = norm(FEM_cells(n).vertices(edge_def(i,1),:) - FEM_cells(n).vertices(edge_def(i,2),:));
    end
    FEM_cells(n).dofs_global_indices = cell_dofs_global_indices(n,:);

    FEM_cells(n).V_e_mat = [FEM_cells(n).vertices(1,1) FEM_cells(n).vertices(2,1) FEM_cells(n).vertices(3,1) FEM_cells(n).vertices(4,1);
                            FEM_cells(n).vertices(1,2) FEM_cells(n).vertices(2,2) FEM_cells(n).vertices(3,2) FEM_cells(n).vertices(4,2);
                            FEM_cells(n).vertices(1,3) FEM_cells(n).vertices(2,3) FEM_cells(n).vertices(3,3) FEM_cells(n).vertices(4,3);
                                       1.0                          1.0                         1.0                      1.0            ];
    FEM_cells(n).V_e = abs(det(FEM_cells(n).V_e_mat)/6.0);
    FEM_cells(n).coeff_e_mat = inv(FEM_cells(n).V_e_mat);
    FEM_cells(n).cell_cond = cond(FEM_cells(n).coeff_e_mat);
    if FEM_cells(n).cell_cond  > 1e15
        display(['No.of FEM Cells: ', num2str(n)])
    end
    FEM_cells(n).a_e = FEM_cells(n).coeff_e_mat(:,4);
    FEM_cells(n).b_e = FEM_cells(n).coeff_e_mat(:,1);
    FEM_cells(n).c_e = FEM_cells(n).coeff_e_mat(:,2);
    FEM_cells(n).d_e = FEM_cells(n).coeff_e_mat(:,3);
    FEM_cells(n).cells_local_dofs_on_Wall = Cells_local_DOF_on_Wall(n,:);
    [face_edge_length{n,1},isRegularTetrahedron(n,1)] = isPositiveTetrahedron(FEM_cells(n).vertices);
end

%%% assemble global_matrix and global_rhs
str = 'Assembling global matrix ...';
disp(str); 

% Calculate the global matrix E and F 
[global_matrix_0, global_matrix_2,local_matrix_E,local_matrix_cond_t,local_matrix_F] = calculate_global_matrix(FEM_cells, dofs_global,a);
for n = 1:n_cells
   local_matrix_cond(n,1) = cond(local_matrix_E{n,1});
   local_matrix_cond_line(n,1) = cond(local_matrix_E{n,1}(1:12,1:12));
   local_matrix_cond_face(n,1) = cond(local_matrix_E{n,1}(13:end,13:end));
end
[local_matrix_cond_sord(:,1), sort_ind(:,1)] = sort(local_matrix_cond(:,1));
global_matrix_0 = global_matrix_0 - (pi/a)*(pi/a)*global_matrix_2;    % A0 = E - gamma^2 * F;

global_matrix_0_resort = global_matrix_0(cell_dofs_global_indices_resort,:);
global_matrix_0_resort = global_matrix_0_resort(:,cell_dofs_global_indices_resort);
global_matrix_2_resort = global_matrix_2(cell_dofs_global_indices_resort,:);
global_matrix_2_resort = global_matrix_2_resort(:,cell_dofs_global_indices_resort);

% toc;tic;
%% matrix B and rhs b
% Declare a matrix to store the global indices of dofs on the
% waveguide wall and the two ports
face_on_port1 = 0;
face_on_port2 = 0;
for m = 1:size(vFaces, 1)
    if vFaces(m,4) == 1
        face_on_port1 = face_on_port1 + 1;    
    elseif vFaces(m,4) == 2
        face_on_port2 = face_on_port2 + 1;                                                    
    end
end
dofs_global_indices_on_port1 = zeros(face_on_port1,dofs_per_face);
dofs_global_indices_on_port2 = zeros(face_on_port2,dofs_per_face);
vertices_global_indices_on_port1 = zeros(face_on_port1,3);
vertices_global_indices_on_port2 = zeros(face_on_port2,3);
Port1_local_DOF_on_Wall = zeros(face_on_port1,dofs_per_face);
Port2_local_DOF_on_Wall = zeros(face_on_port2,dofs_per_face);

face_on_port1 = 0;
face_on_port2 = 0;
for m = 1:size(vFaces, 1)
    if vFaces(m,4) == 1
        face_on_port1 = face_on_port1 + 1;
        dofs_global_indices_on_port1(face_on_port1,:) = boundaryFace_dofs_global_indices(m,:);
        vertices_global_indices_on_port1(face_on_port1,:) = vFaces(m,1:3);   
        Port1_local_DOF_on_Wall(face_on_port1,:) = Faces_local_DOF_on_Wall(m,:);
    
    elseif vFaces(m,4) == 2
        face_on_port2 = face_on_port2 + 1;
        dofs_global_indices_on_port2(face_on_port2,:) = boundaryFace_dofs_global_indices(m,:);
        vertices_global_indices_on_port2(face_on_port2,:) = vFaces(m,1:3);   
        Port2_local_DOF_on_Wall(face_on_port2,:) = Faces_local_DOF_on_Wall(m,:);                                                     
    end
end

%%%%% storage the index and value for global variable
% var_for_global.dofs_global = dofs_global;
% var_for_global.Nodes = Nodes;
% var_for_global.vCells = vCells;
% var_for_global.vFaces = vFaces;
% var_for_global.n_cells = n_cells;
% var_for_global.dofs_on_wall = dofs_on_wall;
% var_for_global.dofs_on_ports = dofs_on_ports;
% var_for_global.boundaryFace_dofs_global_indices = boundaryFace_dofs_global_indices;
% var_for_global.Faces_local_DOF_on_Wall = Faces_local_DOF_on_Wall;

port_var_for_global.face_on_port1 = face_on_port1;
port_var_for_global.face_on_port2 = face_on_port2;
port_var_for_global.dofs_global_indices_on_port1 = dofs_global_indices_on_port1;
port_var_for_global.dofs_global_indices_on_port2 = dofs_global_indices_on_port2;
port_var_for_global.vertices_global_indices_on_port1 = vertices_global_indices_on_port1;
port_var_for_global.vertices_global_indices_on_port2 = vertices_global_indices_on_port2;
port_var_for_global.Port1_local_DOF_on_Wall = Port1_local_DOF_on_Wall;
port_var_for_global.Port2_local_DOF_on_Wall = Port2_local_DOF_on_Wall;


% Calculate the integration on ports
intTri_port1 = zeros(face_on_port1, dofs_per_face);
intTri_port2 = zeros(face_on_port2, dofs_per_face);
for n_face = 1:face_on_port1    
        vlists = vertices_global_indices_on_port1(n_face,1:3);
        intTri_port1(n_face,:) = intTri_ports11(vlists, Nodes, a);
end
for n_face = 1:face_on_port2    
        vlists = vertices_global_indices_on_port2(n_face,1:3);
        intTri_port2(n_face,:) = intTri_ports22(vlists, Nodes, a);
end   
toc;tic;
%%% assemble global_matrix and global_rhs
str = 'Assembling global rhs ...';
disp(str); 

% Calculate the global B 
[global_matrix_1] = calculate_global_B(Nodes,dofs_global,port_var_for_global);
global_matrix_1_resort = global_matrix_1(cell_dofs_global_indices_resort,:);
global_matrix_1_resort = global_matrix_1_resort(:,cell_dofs_global_indices_resort);

% Calculate the global rhs b
[global_rhs_1] = calculate_global_rhs(intTri_port1,dofs_global,port_var_for_global);
global_rhs_1_resort = global_rhs_1(cell_dofs_global_indices_resort,1);

[global_rhs_2] = calculate_global_rhs_2(intTri_port2,dofs_global,port_var_for_global);
global_rhs_2_resort = global_rhs_2(cell_dofs_global_indices_resort,1);

toc;tic;            
%% %% Calculate the solution at solution frequency #1 %%%%%%%%%%%%%%%%%%%%%%%
nf = size(freq_all,2);
A_norm_freq = zeros(nf,1);
for fi = [1:nf]
    f = freq_all(fi);
    str = ['Solving the solution frequency: ', num2str(f/1e9), ' GHz'];
    disp(str);
    omega = 2.0*pi*f;
    mu0 = 4.0*pi*1e-7;       % permeability of free space
    eps0 = 8.854*1e-12;      % permittivity of free space

    k0_sq = omega*omega*mu0*eps0;
    kz10 = sqrt(k0_sq - (pi/a)*(pi/a));
    gamma_0 = 1j*kz10;

    A = global_matrix_0 + gamma_0*global_matrix_1 + gamma_0*gamma_0*global_matrix_2;
    A_resort = global_matrix_0_resort + gamma_0*global_matrix_1_resort + gamma_0*gamma_0*global_matrix_2_resort;
    x = A\global_rhs_1;
    x_resort = x(cell_dofs_global_indices_resort);
    FEM_condition = condest(A);
    
    A_resort_norm = sqrt(sum(abs(A_resort).^2));
    A_resort2 = A_resort./A_resort_norm;
    % FEM_condition = condest(A_resort2);

%%% ********************** Calculate eig value ***************************
    tic;
% [line_max_eig,line_max_eig_vector,line_max_nite] = pmethod(A_resort(1:lines_dofs_num,1:lines_dofs_num),...
%     x_resort(1:lines_dofs_num));
line_max_eig2 = eigs(A_resort(1:lines_dofs_num,1:lines_dofs_num),1);
line_max_eig = abs(line_max_eig2);
line_min_eig2 = eigs(A_resort(1:lines_dofs_num,1:lines_dofs_num),1,"smallestabs");
line_min_eig3 = abs(line_min_eig2);
toc;tic;
% [face_max_eig,face_max_eig_vector,face_max_nite] = pmethod(A_resort(lines_dofs_num+1:end,lines_dofs_num+1:end),...
%     x_resort(lines_dofs_num+1:end,1));
% [A_max_eig,A_max_eig_vector,A_max_nite] = pmethod(A_resort,x_resort);
A_max_eig2 = eigs(A_resort,1);
A_max_eig = abs(A_max_eig2);
% face_min_eig = eigs(A_resort(lines_dofs_num+1:end,lines_dofs_num+1:end),1,"smallestabs");
% face_min_eig = abs(face_min_eig);
toc;

%% ****************** for resorted FEM matrix with a coefficient in dofs of faces
coefficient = sqrt(line_max_eig/A_max_eig);

coefficient_col1 = max(abs(A_resort(lines_dofs_num+1:end,1:lines_dofs_num)),[],2);
coefficient_row1 = max(abs(A_resort(1:lines_dofs_num,lines_dofs_num+1:end)),[],1);
% col_zero_index = sum(A_resort(lines_dofs_num+1:end,1:lines_dofs_num) ~= 0, 2) == 0;
% row_zero_index = sum(A_resort(1:lines_dofs_num,lines_dofs_num+1:end) ~= 0, 1) == 0;

line_low_max_threshold = 1/20*mean(max(abs(A_resort(1:lines_dofs_num,1:lines_dofs_num)),[],1));

face_row_max = max(abs(A_resort(lines_dofs_num+1:end,lines_dofs_num+1:end)),[],1);
face_low_max_threshold = 1/20*mean(max(abs(A_resort(lines_dofs_num+1:end,lines_dofs_num+1:end)),[],1));
face_coefficient_row5 = sqrt(face_low_max_threshold./face_row_max);
face_coefficient_row5(face_row_max<(face_low_max_threshold)) = 1;

coefficient_col = sqrt(line_low_max_threshold./face_row_max.');
coefficient_row = sqrt(line_low_max_threshold./face_row_max);

line_row_max = (max(abs(A_resort(1:lines_dofs_num,1:lines_dofs_num)),[],1));
coefficient_row5 = sqrt(line_low_max_threshold./line_row_max);
coefficient_row5(line_row_max<(line_low_max_threshold)) = 1;


cond_multi_row = [coefficient_row5, coefficient_row];
cond_multi_col = [coefficient_row5.'; coefficient_col];

global_rhs_1_revalued = cond_multi_col.*global_rhs_1_resort;
global_rhs_2_revalued = cond_multi_col.*global_rhs_2_resort;

nozeros_num = find(global_rhs_1_revalued);
index_port = [1:dofs_global].';
index_port(nozeros_num) = [];
index_port = [nozeros_num;index_port];

A_revalued = (cond_multi_col.*A_resort).*cond_multi_row;
x_revalued = A_revalued\global_rhs_1_revalued;
x_revalued_2 = (cond_multi_row.').*x_revalued;

FEM_condition2 = condest(A_revalued);
xx_diff = max(abs(x_revalued_2-x_resort));

%% 为快速扫频做处理
K_resort=(global_matrix_1_resort + 2*gamma_0*global_matrix_2_resort);
K_revalued = (cond_multi_col.*K_resort).*cond_multi_row;
K_norm = norm(full(K_revalued));
K_revalued = K_revalued/K_norm;
K_revalued2 = K_revalued(index_port,:);
K_revalued2 = K_revalued2(:,index_port);


A_norm = norm(full(A_revalued));
A_native = blkdiag(A_revalued(index_port,index_port) / A_norm, speye(diff_2power));
b_native = [global_rhs_1_revalued(index_port) / A_norm; zeros(diff_2power,1)];
b2_native = [global_rhs_2_revalued(index_port) / A_norm; zeros(diff_2power,1)];
[~, row_index] = max(abs(b_native) ./ max(vecnorm(A_native,2,2), realmin));
port1_support = find(b_native);
port2_support = find(b2_native);
row_support = find(A_native(row_index,:)).';
leading = unique([port1_support; port2_support; row_support], 'stable');
order = [leading; setdiff((1:size(A_native,1)).', leading, 'stable')];
assert(dofs_global == 506 && isequal(size(A_native),[512,512]));
assert(all(isfinite(nonzeros(A_native))) && all(isfinite(b_native)) && all(isfinite(b2_native)));
Store_MatrixMarket_for_Py(sparse(A_native(order,order)), fullfile(output_dir,'A_revalued_512_1.mtx'));
Store_MatrixMarket_for_Py(sparse(b_native(order)), fullfile(output_dir,'b_revalued_512_1.mtx'));
Store_MatrixMarket_for_Py(sparse(b2_native(order)), fullfile(output_dir,'b2_revalued_512_1.mtx'));
writematrix(order, fullfile(output_dir,'basis_order_1.csv'));
end
end
