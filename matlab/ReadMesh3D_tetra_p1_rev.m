function [nodes, Faces, Cells, nNodes, nFaces, nCells, Lines_group, Lines_boundary, Faces_group, Faces_boundary, File_head, File_bot] = ReadMesh3D_tetra_p1_rev(fileName)

%%%%% Read the nodes %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
    % Save the format before nodes
    fileID = fopen(fileName,'r');
    File_head = cell(11,1);
    for i=1:11
        File_head{i,1} = fgetl(fileID);
        if strcmp(File_head{i,1}, '$Nodes')
            break;
        end
    end

    % Load all the nodes
    nNodes = fscanf(fileID,'%d',1);
    nodes = zeros(nNodes,3); % data of the position of the points
    for i = 1:nNodes
        fscanf(fileID,'%s',1);
        nodes(i,1) = fscanf(fileID,'%f',1);
        nodes(i,2) = fscanf(fileID,'%f',1);
        nodes(i,3) = fscanf(fileID,'%f',1);
    end
    
    % save the format before nodes
    fgetl(fileID);
    r1 = fgetl(fileID);
    r2 = fgetl(fileID);
    r3 = fgetl(fileID);
    nELM = str2double(r3);
    File_bot = cell(nELM+4,1);
    File_bot{1,1} = r1;
    File_bot{2,1} = r2;
    File_bot{3,1} = r3;
    
    n = [6,7,8,9];
    nPoints = 0;
    nLines = 0;
    nFaces = 0;
    ELM_tmp = zeros(nELM,n(4));
    for i=1:nELM
        File_bot{3+i,1} = fgetl(fileID); 
        r = str2num(File_bot{3+i,1});
        if size(r,2) == n(1)
            nPoints = nPoints + 1;
            ELM_tmp(i,1:n(1)) = r;
        elseif size(r,2) == n(2)
            nLines = nLines + 1;
            ELM_tmp(i,1:n(2)) = r;
        elseif size(r,2) == n(3)
            nFaces = nFaces + 1;
            ELM_tmp(i,1:n(3)) = r;  
        else
            ELM_tmp(i,:) = r;
        end
    end 
    nCells = nELM - nPoints - nLines - nFaces;
    
    File_bot{nELM+4,1} = fgetl(fileID); 

%  Points defination
if nPoints ~= 0
    Points = sort(ELM_tmp(1:nPoints, 6:6),2);
else
    Points = [];
end

% Lines defination
if nLines ~= 0 
    Lines_tmp = ELM_tmp(nPoints+1:nPoints+nLines, 5:7);
    n = ones(Lines_tmp(size(Lines_tmp,1),1),1);
    for i = 1:size(Lines_tmp,1)
        Lines_group{Lines_tmp(i,1),1}(1,n(Lines_tmp(i,1)):n(Lines_tmp(i,1))+1) = Lines_tmp(i,2:3);
        n(Lines_tmp(i,1)) = n(Lines_tmp(i,1)) + 2;
    end
    Lines_group = Lines_group(~cellfun('isempty',Lines_group));
    for i = 1:size(Lines_group,1)
        Lines_group{i} = unique(Lines_group{i});
    end
    for i = 1:size(Lines_group,1)
        Lines_boundary{i,1} = unique(Lines_group{i}(1:2));
    end
    
    Lines = sort(Lines_tmp(:,2:3),2);
else
    Lines_group = [];
    Lines_boundary = [];
    Lines = [];
end

% Faces defination
if nFaces ~= 0
    Faces_tmp = ELM_tmp(nPoints+nLines+1:nPoints+nLines+nFaces,5:8);
    n = ones(Faces_tmp(size(Faces_tmp,1),1),1);
    for i = 1:size(Faces_tmp,1)
        Faces_group{Faces_tmp(i,1),1}(1,n(Faces_tmp(i,1)):n(Faces_tmp(i,1))+2) = Faces_tmp(i,2:4);
        n(Faces_tmp(i,1)) = n(Faces_tmp(i,1)) + 3;
    end
    Faces_group = Faces_group(~cellfun('isempty',Faces_group));
    for i = 1:size(Faces_group,1)
        Faces_group{i} = unique(Faces_group{i});
    end
    
    Faces_boundary = cell(i,1);
    for i = 1:size(Faces_boundary,1)
        for j = 1:size(Lines_boundary,1)
            if all(ismember(Lines_boundary{j},Faces_group{i}))
                Faces_boundary{i,1} = [Faces_boundary{i,1} Lines_group{j}];
            end
        end
    end
    for i = 1:size(Faces_boundary,1)
        Faces_boundary{i} = unique(Faces_boundary{i});
    end
    
    Faces = [sort(Faces_tmp(:,2:4),2) ELM_tmp(nPoints+nLines+1:nPoints+nLines+nFaces,4)];
else
    Faces_group = [];
    Faces_boundary = [];
    Faces = [];
end
    
% Cells defination    
    Cells = sort(ELM_tmp(nPoints+nLines+nFaces+1:nELM, 6:9),2);
    
%     for i=1:nCells-1
%         File_bot{3+nFaces+i,1} = fgetl(fileID); 
%         Cells_tmp(i,:) = str2num(File_bot{3+nFaces+i,1});
%     end
%    
%     
%     File_bot{nELM+4,1} = fgetl(fileID); 
    fclose(fileID);

%%%%% Read the edges %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
    % Jump the redundant data
%     fileID1 = fopen(fileName,'r');
%     for i=1:nNodes*4+1000
%         r = fscanf(fileID1,'%s',1);
%         if strcmp(r, '$Elements')
%             break
%         end
%     end
% 
%     n_total = fscanf(fileID1,'%d',1);
%     n1 = 8;
%     n2 = 9;
%     nFaces = 0;
% 
%     % Jump the line connection
%     for i=1:n_total
%         for j = 1:n1
%             Faces_tmp(i,j) = fscanf(fileID,'%d',1);
%         end
%         if Faces_tmp(i,2) == 4
%             nCells = n_total - nFaces;
%             Cells_tmp = zeros(nCells,n2);
%             for j = 1:n1
%                 Cells_tmp(1,j) = Faces_tmp(i,j);
%             end
%             for j = n1+1:n2
%                 Cells_tmp(1,j) = fscanf(fileID,'%d',1);
%             end
%             break;
%         end
%         nFaces = nFaces + 1;    
%     end
%     
%     Faces_tmp_sort = sort(Faces_tmp(1:nFaces,6:8),2);
%     Faces = [Faces_tmp_sort Faces_tmp(1:nFaces,4)];
%     
%     for i = 2:nCells
%         for j = 1:n2
%             Cells_tmp(i,j) = fscanf(fileID,'%d',1);
%         end
%     end         
%     
%     Cells = sort(Cells_tmp(1:nCells, 6:9),2);
%         
%     fclose(fileID1);
end