function [dofs_global, Cells_DOF, Faces_DOF, Cells_local_DOF_on_Wall, Faces_local_DOF_on_Wall, dofs_on_wall, dofs_on_ports] = DOF_generator_tetra_p1(nNodes,vCells, vFaces)

% [Nodes, vFaces, vCells, nNodes, nFaces, n_cells, File_head, File_bot] = ReadMesh3D_tetra_faceID('hollow_manual_with_physical_entities_factor10_123.msh'); 
% tic;
nCells = size(vCells, 1);
nFaces = size(vFaces, 1);
ne = 6;
nf = 4;
nes = 3;
dofs_per_cell = 20;
dofs_per_face = 8;

Cells_DOF = zeros(nCells,dofs_per_cell);                 % Cells containing the information of the index of DOF
Faces_DOF = zeros(nFaces,dofs_per_face);
dofs_global = 0;

% DOF_edge = zeros(1,2);
% DOF_face = zeros(1,3);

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
% tic;
%%% assemble Cells_DOF
DOF_edge = sparse(nNodes,nNodes);
DOF_face = cell(nNodes,1);
for i = 1:nNodes
    DOF_face{i} = sparse(nNodes,nNodes);
end

for i = 1:nCells
    for j = 1:ne
        DOF_edge_tmp = [vCells(i,edge_def(j,1)),vCells(i,edge_def(j,2))];
        if DOF_edge(DOF_edge_tmp(1),DOF_edge_tmp(2)) == 0
            dofs_global = dofs_global + 1;
            DOF_edge(DOF_edge_tmp(1),DOF_edge_tmp(2)) = dofs_global;
            Cells_DOF(i,j) = dofs_global;  
        else
            Cells_DOF(i,j) = DOF_edge(DOF_edge_tmp(1),DOF_edge_tmp(2)); 
        end
    end
    for j = 1:ne
        DOF_edge_tmp = [vCells(i,edge_def(j,2)),vCells(i,edge_def(j,1))];
        if DOF_edge(DOF_edge_tmp(1),DOF_edge_tmp(2)) == 0
            dofs_global = dofs_global + 1;
            DOF_edge(DOF_edge_tmp(1),DOF_edge_tmp(2)) = dofs_global;
            Cells_DOF(i,ne+j) = dofs_global;  
        else
            Cells_DOF(i,ne+j) = DOF_edge(DOF_edge_tmp(1),DOF_edge_tmp(2)); 
        end
    end
    for j = 1:nf
        DOF_face_tmp = [vCells(i,face_def(j,1)),vCells(i,face_def(j,2)),vCells(i,face_def(j,3))];
        if DOF_face{DOF_face_tmp(1)}(DOF_face_tmp(2),DOF_face_tmp(3)) == 0
            dofs_global = dofs_global + 1;
            DOF_face{DOF_face_tmp(1)}(DOF_face_tmp(2),DOF_face_tmp(3)) = dofs_global;
            Cells_DOF(i,ne*2+j) = dofs_global;
        else
            Cells_DOF(i,ne*2+j) = DOF_face{DOF_face_tmp(1)}(DOF_face_tmp(2),DOF_face_tmp(3));   
        end
    end
    for j = 1:nf
        DOF_face_tmp = [vCells(i,face_def(j,3)),vCells(i,face_def(j,2)),vCells(i,face_def(j,1))];
        if DOF_face{DOF_face_tmp(1)}(DOF_face_tmp(2),DOF_face_tmp(3)) == 0
            dofs_global = dofs_global + 1;
            DOF_face{DOF_face_tmp(1)}(DOF_face_tmp(2),DOF_face_tmp(3)) = dofs_global;
            Cells_DOF(i,ne*2+nf+j) = dofs_global; 
        else
            Cells_DOF(i,ne*2+nf+j) = DOF_face{DOF_face_tmp(1)}(DOF_face_tmp(2),DOF_face_tmp(3));   
        end
    end
end
% toc;tic;
%%%% assemble Faces_DOF
for i = 1:nFaces
    for j = 1:nes
        DOF_edge_tmp = [vFaces(i,edge_surface_def(j,1)),vFaces(i,edge_surface_def(j,2))];
        Faces_DOF(i,j) = DOF_edge(DOF_edge_tmp(1),DOF_edge_tmp(2));   
    end
    for j = 1:nes
        DOF_edge_tmp = [vFaces(i,edge_surface_def(j,2)),vFaces(i,edge_surface_def(j,1))];
        Faces_DOF(i,nes+j) = DOF_edge(DOF_edge_tmp(1),DOF_edge_tmp(2));   
    end
    
    DOF_face_tmp = [vFaces(i,1),vFaces(i,2),vFaces(i,3)];
    Faces_DOF(i,nes*2+1) = DOF_face{DOF_face_tmp(1)}(DOF_face_tmp(2),DOF_face_tmp(3));  
    
    DOF_face_tmp = [vFaces(i,3),vFaces(i,2),vFaces(i,1)];
    Faces_DOF(i,nes*2+2) = DOF_face{DOF_face_tmp(1)}(DOF_face_tmp(2),DOF_face_tmp(3));  
end

% toc;tic;
%%%% assemble dofs_on_wall
number_dofs_on_wall = 0;
dofs_on_wall = [];
dofs_on_wall_edge = sparse(nNodes,nNodes);
dofs_on_wall_face = cell(nNodes,1);
for i = 1:nNodes
    dofs_on_wall_face{i} = sparse(nNodes,nNodes);
end
for i = 1:nFaces
    if vFaces(i,4) == 3
        for j = 1:nes
            DOF_edge_tmp = [vFaces(i,edge_surface_def(j,1)),vFaces(i,edge_surface_def(j,2))];
            if dofs_on_wall_edge(DOF_edge_tmp(1),DOF_edge_tmp(2)) == 0
                dofs_on_wall_edge(DOF_edge_tmp(1),DOF_edge_tmp(2)) = DOF_edge(DOF_edge_tmp(1),DOF_edge_tmp(2));
                number_dofs_on_wall = number_dofs_on_wall + 1;
                dofs_on_wall(number_dofs_on_wall,1) = DOF_edge(DOF_edge_tmp(1),DOF_edge_tmp(2));
            end
        end
        for j = 1:nes
            DOF_edge_tmp = [vFaces(i,edge_surface_def(j,2)),vFaces(i,edge_surface_def(j,1))];
            if dofs_on_wall_edge(DOF_edge_tmp(1),DOF_edge_tmp(2)) == 0
                dofs_on_wall_edge(DOF_edge_tmp(1),DOF_edge_tmp(2)) = DOF_edge(DOF_edge_tmp(1),DOF_edge_tmp(2));
                number_dofs_on_wall = number_dofs_on_wall + 1;
                dofs_on_wall(number_dofs_on_wall,1) = DOF_edge(DOF_edge_tmp(1),DOF_edge_tmp(2));
            end
        end
        DOF_face_tmp = [vFaces(i,1),vFaces(i,2),vFaces(i,3)];
        if dofs_on_wall_face{DOF_face_tmp(1)}(DOF_face_tmp(2),DOF_face_tmp(3)) == 0
            dofs_on_wall_face{DOF_face_tmp(1)}(DOF_face_tmp(2),DOF_face_tmp(3)) = DOF_face{DOF_face_tmp(1)}(DOF_face_tmp(2),DOF_face_tmp(3));
            number_dofs_on_wall = number_dofs_on_wall + 1;
            dofs_on_wall(number_dofs_on_wall,1) = DOF_face{DOF_face_tmp(1)}(DOF_face_tmp(2),DOF_face_tmp(3));
        end
        DOF_face_tmp = [vFaces(i,3),vFaces(i,2),vFaces(i,1)];
        if dofs_on_wall_face{DOF_face_tmp(1)}(DOF_face_tmp(2),DOF_face_tmp(3)) == 0
            dofs_on_wall_face{DOF_face_tmp(1)}(DOF_face_tmp(2),DOF_face_tmp(3)) = DOF_face{DOF_face_tmp(1)}(DOF_face_tmp(2),DOF_face_tmp(3));
            number_dofs_on_wall = number_dofs_on_wall + 1;
            dofs_on_wall(number_dofs_on_wall,1) = DOF_face{DOF_face_tmp(1)}(DOF_face_tmp(2),DOF_face_tmp(3));
        end  
    end
end
% toc;tic;
%%%% assemble Cells_local_DOF_on_Wall
Cells_local_DOF_on_Wall = zeros(nCells,dofs_per_cell);
for i = 1:nCells
    for j = 1:ne
        DOF_edge_tmp = [vCells(i,edge_def(j,1)),vCells(i,edge_def(j,2))];
        if dofs_on_wall_edge(DOF_edge_tmp(1),DOF_edge_tmp(2)) == 0
            Cells_local_DOF_on_Wall(i,j) = 0;     % 0 means this dof is not on the wall
        else
            Cells_local_DOF_on_Wall(i,j) = 1;     % 1 means this dof is on the wall
        end
    end
    for j = 1:ne
        DOF_edge_tmp = [vCells(i,edge_def(j,2)),vCells(i,edge_def(j,1))];
        if dofs_on_wall_edge(DOF_edge_tmp(1),DOF_edge_tmp(2)) == 0
            Cells_local_DOF_on_Wall(i,ne+j) = 0;     % 0 means this dof is not on the wall
        else
            Cells_local_DOF_on_Wall(i,ne+j) = 1;     % 1 means this dof is on the wall
        end
    end
    for j = 1:nf
        DOF_face_tmp = [vCells(i,face_def(j,1)),vCells(i,face_def(j,2)),vCells(i,face_def(j,3))];
        if dofs_on_wall_face{DOF_face_tmp(1)}(DOF_face_tmp(2),DOF_face_tmp(3))  == 0
            Cells_local_DOF_on_Wall(i,ne*2+j) = 0;     % 0 means this dof is not on the wall
        else
            Cells_local_DOF_on_Wall(i,ne*2+j) = 1;     % 1 means this dof is on the wall
        end
    end
    for j = 1:nf
        DOF_face_tmp = [vCells(i,face_def(j,3)),vCells(i,face_def(j,2)),vCells(i,face_def(j,1))];
        if dofs_on_wall_face{DOF_face_tmp(1)}(DOF_face_tmp(2),DOF_face_tmp(3)) == 0
            Cells_local_DOF_on_Wall(i,ne*2+nf+j) = 0;     % 0 means this dof is not on the wall
        else
            Cells_local_DOF_on_Wall(i,ne*2+nf+j) = 1;     % 1 means this dof is on the wall
        end
    end
end
% toc;tic;
%%%% assemble Faces_local_DOF_on_Wall
Faces_local_DOF_on_Wall = zeros(nFaces,dofs_per_face);
for i = 1:nFaces
    for j = 1:nes
        DOF_edge_tmp = [vFaces(i,edge_surface_def(j,1)),vFaces(i,edge_surface_def(j,2))];
        if dofs_on_wall_edge(DOF_edge_tmp(1),DOF_edge_tmp(2)) == 0
            Faces_local_DOF_on_Wall(i,j) = 0;     % 0 means this dof is not on the wall
        else
            Faces_local_DOF_on_Wall(i,j) = 1;     % 1 means this dof is on the wall
        end
    end
    for j = 1:nes
        DOF_edge_tmp = [vFaces(i,edge_surface_def(j,2)),vFaces(i,edge_surface_def(j,1))];
        if dofs_on_wall_edge(DOF_edge_tmp(1),DOF_edge_tmp(2)) == 0
            Faces_local_DOF_on_Wall(i,nes+j) = 0;     % 0 means this dof is not on the wall
        else
            Faces_local_DOF_on_Wall(i,nes+j) = 1;     % 1 means this dof is on the wall
        end
    end
    DOF_face_tmp = [vFaces(i,1),vFaces(i,2),vFaces(i,3)];
    if dofs_on_wall_face{DOF_face_tmp(1)}(DOF_face_tmp(2),DOF_face_tmp(3))  == 0
        Faces_local_DOF_on_Wall(i,nes*2+1) = 0;     % 0 means this dof is not on the wall
    else
        Faces_local_DOF_on_Wall(i,nes*2+1) = 1;     % 1 means this dof is on the wall
    end

    DOF_face_tmp = [vFaces(i,3),vFaces(i,2),vFaces(i,1)];
    if dofs_on_wall_face{DOF_face_tmp(1)}(DOF_face_tmp(2),DOF_face_tmp(3)) == 0
        Faces_local_DOF_on_Wall(i,nes*2+2) = 0;     % 0 means this dof is not on the wall
    else
        Faces_local_DOF_on_Wall(i,nes*2+2) = 1;     % 1 means this dof is on the wall
    end

end
% toc;tic;
number_dofs_on_ports = 0;
dofs_on_ports = [];
dofs_on_ports_edge = sparse(nNodes,nNodes);
dofs_on_ports_face = cell(nNodes,1);
for i = 1:nNodes
    dofs_on_ports_face{i} = sparse(nNodes,nNodes);
end
for i = 1:nFaces
    if vFaces(i,4) ~= 3
        for j = 1:nes
            DOF_edge_tmp = [vFaces(i,edge_surface_def(j,1)),vFaces(i,edge_surface_def(j,2))];
            if dofs_on_wall_edge(DOF_edge_tmp(1),DOF_edge_tmp(2)) == 0 && dofs_on_ports_edge(DOF_edge_tmp(1),DOF_edge_tmp(2)) == 0
                dofs_on_ports_edge(DOF_edge_tmp(1),DOF_edge_tmp(2)) = DOF_edge(DOF_edge_tmp(1),DOF_edge_tmp(2));
                number_dofs_on_ports = number_dofs_on_ports + 1;
                dofs_on_ports(number_dofs_on_ports,1) = DOF_edge(DOF_edge_tmp(1),DOF_edge_tmp(2));
            end
        end
        for j = 1:nes
            DOF_edge_tmp = [vFaces(i,edge_surface_def(j,2)),vFaces(i,edge_surface_def(j,1))];
            if dofs_on_wall_edge(DOF_edge_tmp(1),DOF_edge_tmp(2)) == 0 && dofs_on_ports_edge(DOF_edge_tmp(1),DOF_edge_tmp(2)) == 0
                dofs_on_ports_edge(DOF_edge_tmp(1),DOF_edge_tmp(2)) = DOF_edge(DOF_edge_tmp(1),DOF_edge_tmp(2));
                number_dofs_on_ports = number_dofs_on_ports + 1;
                dofs_on_ports(number_dofs_on_ports,1) = DOF_edge(DOF_edge_tmp(1),DOF_edge_tmp(2));
            end
        end
        DOF_face_tmp = [vFaces(i,1),vFaces(i,2),vFaces(i,3)];
        if dofs_on_wall_face{DOF_face_tmp(1)}(DOF_face_tmp(2),DOF_face_tmp(3)) == 0 && dofs_on_ports_face{DOF_face_tmp(1)}(DOF_face_tmp(2),DOF_face_tmp(3))== 0
            dofs_on_ports_face{DOF_face_tmp(1)}(DOF_face_tmp(2),DOF_face_tmp(3)) = DOF_face{DOF_face_tmp(1)}(DOF_face_tmp(2),DOF_face_tmp(3));
            number_dofs_on_ports = number_dofs_on_ports + 1;
            dofs_on_ports(number_dofs_on_ports,1) = DOF_face{DOF_face_tmp(1)}(DOF_face_tmp(2),DOF_face_tmp(3));
        end
        DOF_face_tmp = [vFaces(i,3),vFaces(i,2),vFaces(i,1)];
        if dofs_on_wall_face{DOF_face_tmp(1)}(DOF_face_tmp(2),DOF_face_tmp(3)) == 0 && dofs_on_ports_face{DOF_face_tmp(1)}(DOF_face_tmp(2),DOF_face_tmp(3)) == 0
            dofs_on_ports_face{DOF_face_tmp(1)}(DOF_face_tmp(2),DOF_face_tmp(3)) = DOF_face{DOF_face_tmp(1)}(DOF_face_tmp(2),DOF_face_tmp(3));
            number_dofs_on_ports = number_dofs_on_ports + 1;
            dofs_on_ports(number_dofs_on_ports,1) = DOF_face{DOF_face_tmp(1)}(DOF_face_tmp(2),DOF_face_tmp(3));
        end
    end
end
% toc;
   
end

% function [tf, index] = ismember_row(vector, matrix)
%     tf = 0;
%     index_all = all((vector == matrix),2);
%     index = find(index_all);
%     if ~isempty(index)
%         tf = 1;
%     else
%         index = 0;
%     end
% end

% function [tf] = ismember_row_tf(vector, matrix)
%     index_all = all((vector == matrix),2);
%     if sum(index_all == 1)
%         tf = 1;
%     else
%         tf = 0;
%     end
% end
