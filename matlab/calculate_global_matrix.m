function [global_matrix_0, global_matrix_2,local_matrix_E,local_matrix_cond,local_matrix_F] = calculate_global_matrix(FEM_cells, dofs_global,Wa)

dofs_per_cell = 20;
n_cells = size(FEM_cells,2);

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


N = zeros(4,4,4);
P = zeros(4,4,4,4);

M = [2 1 1 1;
     1 2 1 1;
     1 1 2 1;
     1 1 1 2];
M = M/20.0;

Me = cell(2,2);
Mf = cell(3,3);
for l = 1:2
    for k = 1:2
    	Me{k,l} = M(edge_def(:,k),edge_def(:,l));
    end
end
for l = 1:3
    for k = 1:3
    	Mf{k,l} = M(face_def(:,k),face_def(:,l));
    end
end

for i = 1:4
    for j = 1:4
        for k = 1:4
            if (i==j) && (i==k)
                % N(i,j,k) = 6*factorial(3)/factorial(6);
                N(i,j,k) = 6/120;
            elseif (i==j) || (i==k) || (j==k)
                % N(i,j,k) = 6*factorial(2)*factorial(1)/factorial(6);
                N(i,j,k) = 2/120;
            else
                % N(i,j,k) = 6*factorial(1)*factorial(1)*factorial(1)/factorial(6);
                N(i,j,k) = 1/120;
            end
        end
    end
end

N1 = cell(2,3);
for l = 1:3
    for k = 1:2
        for j = 1:4
            for i = 1:6
                N1{k,l}(i,j) = N(edge_def(i,k),face_def(j,edge_surface_def(l,1)),face_def(j,edge_surface_def(l,2)));
            end
        end
    end
end

for i = 1:4
    for j = 1:4
        for k = 1:4
            for l = 1:4
                arr_tmp = [i j k l];
                if sum(arr_tmp == i) == 4
                    % P(i,j,k,l) = 6*factorial(4)/factorial(7);
                    P(i,j,k,l) = 24/840;
                elseif (sum(arr_tmp == i) == 3) || (sum(arr_tmp == j) == 3) || (sum(arr_tmp == k) == 3) || (sum(arr_tmp == l) == 3)
                    % P(i,j,k,l) = 6*factorial(3)*factorial(1)/factorial(7);
                    P(i,j,k,l) = 6/840;
                elseif (sum(arr_tmp == i) == 2) && (sum(arr_tmp == j) == 2) && (sum(arr_tmp == k) == 2) && (sum(arr_tmp == l) == 2)
                    % P(i,j,k,l) = 6*factorial(2)*factorial(2)/factorial(7);
                    P(i,j,k,l) = 4/840;
                elseif (sum(arr_tmp == i) == 2) || (sum(arr_tmp == j) == 2) || (sum(arr_tmp == k) == 2) || (sum(arr_tmp == l) == 2)
                    % P(i,j,k,l) = 6*factorial(2)*factorial(1)*factorial(1)/factorial(7);
                    P(i,j,k,l) = 2/840;
                else 
                    % P(i,j,k,l) = 6*factorial(1)*factorial(1)*factorial(1)*factorial(1)/factorial(7);
                    P(i,j,k,l) = 1/840;
                end
            end
        end
    end
end

P1 = cell(3);

for l = 1:3
    for k = 1:3
        for j = 1:4
            for i = 1:4
                P1{k,l}(i,j) = P(face_def(i,edge_surface_def(k,1)),face_def(i,edge_surface_def(k,2)),face_def(j,edge_surface_def(l,1)),face_def(j,edge_surface_def(l,2)));
            end
        end
    end
end

n_total = n_cells * dofs_per_cell * dofs_per_cell;
i_global = zeros(n_total,1);
j_global = zeros(n_total,1);
value_global_0 = zeros(n_total,1);
value_global_2 = zeros(n_total,1);

for n = 1:n_cells
% tic;
    % Calculate the local matrix
    [local_matrix_0, local_matrix_2] = calculate_local_matrix(FEM_cells(n), Me, Mf, N1, P1);
    local_matrix_E{n,1} = local_matrix_0 - (pi/Wa)*(pi/Wa)*local_matrix_2;
    local_matrix_F{n,1} = (pi/Wa)*(pi/Wa)*local_matrix_2;
    local_matrix_cond(n,1) = cond(local_matrix_E{n,1});
% toc;tic;
    [i_global, j_global, value_global_0, value_global_2] = distribute_local_mat_to_global_mat(n, i_global, j_global, value_global_0, value_global_2, local_matrix_0, local_matrix_2, FEM_cells(n).dofs_global_indices);

% toc;  
end

global_matrix_0 = sparse(i_global,j_global,value_global_0,dofs_global, dofs_global);
global_matrix_2 = sparse(i_global,j_global,value_global_2,dofs_global, dofs_global);

end


function [ i_global, j_global, value_global_0, value_global_2] =  distribute_local_mat_to_global_mat(n, i_global, j_global, value_global_0, value_global_2, local_matrix_0, local_matrix_2, global_dof_indices )
% Distribute the local matrix to the gobal matrix
% at the same time, force some dofs to be zero because of the Dirichlet
% boundary condition (by reading the file containing the indices of dofs on the waveguide wall)
% Author: Jianan Zhang
% Date: 2018/03/12

    dofs_per_cell = 20;
    
%     global_mat = sparse(dofs_global, dofs_global);
    
    n_elm_per_cell = dofs_per_cell * dofs_per_cell;
    
    for i = 1:dofs_per_cell
        for j = 1:dofs_per_cell
           k = (n-1)*n_elm_per_cell + (i-1)*dofs_per_cell + j;
           i_global(k,1) = global_dof_indices(i);
           j_global(k,1) = global_dof_indices(j);
           value_global_0(k,1) = local_matrix_0(i,j); 
           value_global_2(k,1) = local_matrix_2(i,j); 
        end
    end
    
end


function [local_matrix_0, local_matrix_2] = calculate_local_matrix(fem_cell, Me, Mf, N1, P1)
% Calculate local matrix

    dofs_per_cell = 20;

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
%     tic;
    %Calculate the local matrix for the cells inside the waveguid wall
    cells_local_dofs_on_Wall = fem_cell.cells_local_dofs_on_Wall;
    matrix_local_wall = ~or(cells_local_dofs_on_Wall.',cells_local_dofs_on_Wall) | eye(dofs_per_cell);
    
    l_e = fem_cell.l_e;
    l_e_T = l_e';
    V_e = fem_cell.V_e;
%     a_e = fem_cell.a_e;
    b_e = fem_cell.b_e;
    c_e = fem_cell.c_e;
    d_e = fem_cell.d_e;
%      tic;     
    v = zeros(3,4,4);
    phi= zeros(4,4);     
    for j = 1:4
        for i = 1:4
            v(:,i,j) = [c_e(i)*d_e(j)-c_e(j)*d_e(i); b_e(j)*d_e(i)-b_e(i)*d_e(j); b_e(i)*c_e(j)-b_e(j)*c_e(i)];
            phi(i,j) = b_e(i)*b_e(j) + c_e(i)*c_e(j) + d_e(i)*d_e(j);
        end
    end
%     toc;tic;
    ve = zeros(3,6);
    for i = 1:6
        ve(:,i) = v(:,edge_def(i,1),edge_def(i,2));
    end
    ve_T = ve';
%     ve_T = ve_T;
    vf = cell(3,1);
    vf_T = cell(3,1);
    for k = 1:3
        for i = 1:4
            vf{k}(:,i) = v(:,face_def(i,edge_surface_def(k,1)),face_def(i,edge_surface_def(k,2)));
        end
        vf_T{k} = vf{k}';
    end
    phi_e = cell(2);
    for l = 1:2
        for k = 1:2
            phi_e{k,l} = phi(edge_def(:,k),edge_def(:,l));
        end
    end
    phi_ef = cell(2,3);
    for l = 1:3
        for k = 1:2
            phi_ef{k,l} = phi(edge_def(:,k),face_def(:,l));
        end
    end
    phi_f = cell(3);
    for l = 1:3
        for k = 1:3
            phi_f{k,l} = phi(face_def(:,k),face_def(:,l));
        end
    end
    
    
%         phi(i,j) = b_e(i)*b_e(j) + c_e(i)*c_e(j) + d_e(i)*d_e(j);

    % calculate E_ij, where i,j = 1,2,...,20
%     toc;tic;
    E_e1e1 = V_e*(l_e*l_e_T).* (ve_T * ve);
%      toc;tic;
    E_e1f1 = V_e*(l_e .* ve_T) * (2*vf{3} + vf{2} - vf{1})/4.0;
    E_e1f2 = V_e*(l_e .* ve_T) * (vf{3} + 2*vf{2} + vf{1})/4.0;
%     toc;tic;
    E_f1f1 = V_e*( 4*Mf{1,1} .* (vf_T{3}*vf{3})...
                  + 2*Mf{1,2} .* (vf_T{3}*vf{2})...
                  - 2*Mf{1,3} .* (vf_T{3}*vf{1})...
                  + 2*Mf{2,1} .* (vf_T{2}*vf{3})...
                  +   Mf{2,2} .* (vf_T{2}*vf{2})...
                  -   Mf{2,3} .* (vf_T{2}*vf{1})...
                  - 2*Mf{3,1} .* (vf_T{1}*vf{3})...
                  -   Mf{3,2} .* (vf_T{1}*vf{2})...
                  +   Mf{3,3} .* (vf_T{1}*vf{1}));
              
    E_f1f2 = V_e*( 2*Mf{1,1} .* (vf_T{3}*vf{3})...
                  + 4*Mf{1,2} .* (vf_T{3}*vf{2})...
                  + 2*Mf{1,3} .* (vf_T{3}*vf{1})...
                  +   Mf{2,1} .* (vf_T{2}*vf{3})...
                  + 2*Mf{2,2} .* (vf_T{2}*vf{2})...
                  +   Mf{2,3} .* (vf_T{2}*vf{1})...
                  -   Mf{3,1} .* (vf_T{1}*vf{3})...
                  - 2*Mf{3,2} .* (vf_T{1}*vf{2})...
                  -   Mf{3,3} .* (vf_T{1}*vf{1}));
              
    E_f2f2 = V_e*(   Mf{1,1} .* (vf_T{3}*vf{3})...
                  + 2*Mf{1,2} .* (vf_T{3}*vf{2})...
                  +   Mf{1,3} .* (vf_T{3}*vf{1})...
                  + 2*Mf{2,1} .* (vf_T{2}*vf{3})...
                  + 4*Mf{2,2} .* (vf_T{2}*vf{2})...
                  + 2*Mf{2,3} .* (vf_T{2}*vf{1})...
                  +   Mf{3,1} .* (vf_T{1}*vf{3})...
                  + 2*Mf{3,2} .* (vf_T{1}*vf{2})...
                  +   Mf{3,3} .* (vf_T{1}*vf{1}));
%     toc;tic;
    E_e1e2 = -E_e1e1;
    E_e2e2 =  E_e1e1;
    E_e2f1 = -E_e1f1;
    E_e2f2 = -E_e1f2;
    
    % E is symmetrical
    E_e2e1 =  E_e1e2';
    E_f1e1 =  E_e1f1';
    E_f1e2 =  E_e2f1';
    E_f2e1 =  E_e1f2';
    E_f2e2 =  E_e2f2';
    E_f2f1 =  E_f1f2';
%     toc;tic;
    E = [E_e1e1 E_e1e2 E_e1f1 E_e1f2;
         E_e2e1 E_e2e2 E_e2f1 E_e2f2;
         E_f1e1 E_f1e2 E_f1f1 E_f1f2;
         E_f2e1 E_f2e2 E_f2f1 E_f2f2]  .* matrix_local_wall;

%     local_matrix_0 = E;
    
    % calculate F_ij, where i,j = 1,2,...,20
      
%     toc;tic;
 
    F_e1e1 = V_e*(l_e*l_e_T) .* phi_e{2,2} .* Me{1,1};
    F_e1e2 = V_e*(l_e*l_e_T) .* phi_e{2,1} .* Me{1,2};
    F_e2e2 = V_e*(l_e*l_e_T) .* phi_e{1,1} .* Me{2,2};
%     toc;tic;
 
    F_e1f1 = V_e*l_e .* ( phi_ef{2,3}.* N1{1,1}...
                                         - phi_ef{2,2} .* N1{1,2});
    F_e2f1 = V_e*l_e .* ( phi_ef{1,3} .* N1{2,1}...
                                         - phi_ef{1,2} .* N1{2,2});
    F_e1f2 = V_e*l_e .* ( phi_ef{2,3} .* N1{1,1}...
                                         - phi_ef{2,1} .* N1{1,3});
    F_e2f2 = V_e*l_e .* ( phi_ef{1,3} .* N1{2,1}...
                                         - phi_ef{1,1} .* N1{2,3});        
%     toc;tic;
    F_f1f1 = V_e*( phi_f{3,3} .* P1{1,1} ...
                                  - phi_f{3,2} .* P1{1,2} ...
                                  - phi_f{2,3} .* P1{2,1} ...                    
                                  + phi_f{2,2} .* P1{2,2});
    F_f1f2 = V_e*( phi_f{3,3} .* P1{1,1} ...
                                  - phi_f{3,1} .* P1{1,3} ...
                                  - phi_f{2,3} .* P1{2,1} ...                    
                                  + phi_f{2,1} .* P1{2,3});
    F_f2f2 = V_e*( phi_f{3,3} .* P1{1,1} ...
                                  - phi_f{3,1} .* P1{1,3} ...
                                  - phi_f{1,3} .* P1{3,1} ...                    
                                  + phi_f{1,1} .* P1{3,3});
%     toc;tic;
    % F is also symmetrical
    F_e2e1 =  F_e1e2';
    F_f1e1 =  F_e1f1';
    F_f1e2 =  F_e2f1';
    F_f2e1 =  F_e1f2';
    F_f2e2 =  F_e2f2';
    F_f2f1 =  F_f1f2';
%     toc;tic;
    F = [F_e1e1 F_e1e2 F_e1f1 F_e1f2;
         F_e2e1 F_e2e2 F_e2f1 F_e2f2;
         F_f1e1 F_f1e2 F_f1f1 F_f1f2;
         F_f2e1 F_f2e2 F_f2f1 F_f2f2] .* matrix_local_wall;
% toc;tic;
    local_matrix_2 = F;
    local_matrix_0 = E;  
%     toc;
   
end


