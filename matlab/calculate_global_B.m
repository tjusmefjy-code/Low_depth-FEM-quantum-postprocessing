function [global_B] = calculate_global_B(Nodes,dofs_global,port_var_for_global)
 
%     global dofs_global
%     global edge_surface_def
%     global face_surface_def
%     global Nodes
%     global dofs_per_face
%     global face_on_port1
%     global face_on_port2
%     global dofs_global_indices_on_port1
%     global dofs_global_indices_on_port2
%     global vertices_global_indices_on_port1
%     global vertices_global_indices_on_port2
%     global Port1_local_DOF_on_Wall
%     global Port2_local_DOF_on_Wall
    
    face_on_port1 = port_var_for_global.face_on_port1;
    face_on_port2 = port_var_for_global.face_on_port2;
    dofs_global_indices_on_port1 = port_var_for_global.dofs_global_indices_on_port1;
    dofs_global_indices_on_port2 = port_var_for_global.dofs_global_indices_on_port2;
    vertices_global_indices_on_port1 = port_var_for_global.vertices_global_indices_on_port1;
    vertices_global_indices_on_port2 = port_var_for_global.vertices_global_indices_on_port2;
    Port1_local_DOF_on_Wall = port_var_for_global.Port1_local_DOF_on_Wall;
    Port2_local_DOF_on_Wall = port_var_for_global.Port2_local_DOF_on_Wall;
    
    edge_surface_def = [1 2;
                        1 3;
                        2 3];
    face_surface_def = [1 2 3];
    dofs_per_face = 8;

    M = [2 1 1;
         1 2 1;
         1 1 2];
    M = M/12.0;
     
    N = zeros(3,3,3);
    P = zeros(3,3,3,3);
    for i = 1:3
        for j = 1:3
            for k = 1:3
                if (i==j) && (i==k)
                    N(i,j,k) = 2*factorial(3)/factorial(5);
                elseif (i==j) || (i==k) || (j==k)
                    N(i,j,k) = 2*factorial(2)*factorial(1)/factorial(5);
                else
                    N(i,j,k) = 2*factorial(1)*factorial(1)*factorial(1)/factorial(5);
                end
            end
        end
    end
    
    for i = 1:3
        for j = 1:3
            for k = 1:3
                for l = 1:3
                    arr_tmp = [i j k l];
                    if sum(arr_tmp == i) == 4
                        P(i,j,k,l) = 2*factorial(4)/factorial(6);
                    elseif (sum(arr_tmp == i) == 3) || (sum(arr_tmp == j) == 3) || (sum(arr_tmp == k) == 3) || (sum(arr_tmp == l) == 3)
                        P(i,j,k,l) = 2*factorial(3)*factorial(1)/factorial(6); 
                    elseif (sum(arr_tmp == i) == 2) && (sum(arr_tmp == j) == 2) && (sum(arr_tmp == k) == 2) && (sum(arr_tmp == l) == 2)
                        P(i,j,k,l) = 2*factorial(2)*factorial(2)/factorial(6); 
                    else 
                        P(i,j,k,l) = 2*factorial(2)*factorial(1)*factorial(1)/factorial(6); 
                    end
                end
            end
        end
    end
    
    vlists_on_ports = [vertices_global_indices_on_port1; vertices_global_indices_on_port2];
    dofs_on_ports = [dofs_global_indices_on_port1; dofs_global_indices_on_port2];
    Ports_local_DOF_on_Wall = [Port1_local_DOF_on_Wall; Port2_local_DOF_on_Wall];
    global_n = 0;
    n_total = (face_on_port1 + face_on_port2)*dofs_per_face*dofs_per_face;
    global_i= zeros(n_total,1);
    global_j= zeros(n_total,1);
    global_B_value = zeros(n_total,1);
    % for each face on port 1, cacluate B
    for n = 1:face_on_port1 + face_on_port2  
        % calculate l_e, b_e, c_e, and delta_e for each face
        vlists = vlists_on_ports(n,:);
        l_e_2D = [norm(Nodes(vlists(1),:) - Nodes(vlists(2),:)) norm(Nodes(vlists(1),:) - Nodes(vlists(3),:)) norm(Nodes(vlists(2),:) - Nodes(vlists(3),:))];
        b_e_2D = zeros(3,1);
        c_e_2D = zeros(3,1);

        b_e_2D(1) = Nodes(vlists(2),2) - Nodes(vlists(3),2);
        b_e_2D(2) = Nodes(vlists(3),2) - Nodes(vlists(1),2);
        b_e_2D(3) = Nodes(vlists(1),2) - Nodes(vlists(2),2);

        c_e_2D(1) = Nodes(vlists(3),1) - Nodes(vlists(2),1);
        c_e_2D(2) = Nodes(vlists(1),1) - Nodes(vlists(3),1);
        c_e_2D(3) = Nodes(vlists(2),1) - Nodes(vlists(1),1);   

        delta_e = abs((b_e_2D(1)*c_e_2D(2) - b_e_2D(2)*c_e_2D(1))/2);
        b_e_2D = b_e_2D/2/delta_e;
        c_e_2D = c_e_2D/2/delta_e;
        
        phi = zeros(3,3);
        for i = 1:3
            for j = 1:3
                phi(i,j) = b_e_2D(i)*b_e_2D(j) + c_e_2D(i)*c_e_2D(j);
            end
        end
        
        % The following F need to be modified for 2D case
        F_e1e1 = zeros(3,3);
        F_e1e2 = zeros(3,3);
        F_e1f1 = zeros(3,1);
        F_e1f2 = zeros(3,1);
        F_e2e2 = zeros(3,3);
        F_e2f1 = zeros(3,1);
        F_e2f2 = zeros(3,1);
        F_f1f1 = zeros(1,1);
        F_f1f2 = zeros(1,1);
        F_f2f2 = zeros(1,1);
        
        for i = 1:3
            for j = 1:3
                i_dof = i;
                j_dof = j;
                if i_dof==j_dof || (Ports_local_DOF_on_Wall(n,i_dof) == 0 && Ports_local_DOF_on_Wall(n,j_dof) == 0)
                    F_e1e1(i,j) = delta_e*l_e_2D(i)*l_e_2D(j)*phi(edge_surface_def(i,2),edge_surface_def(j,2))*M(edge_surface_def(i,1),edge_surface_def(j,1));
                end
                i_dof = i;
                j_dof = 3+j;
                if i_dof==j_dof || (Ports_local_DOF_on_Wall(n,i_dof) == 0 && Ports_local_DOF_on_Wall(n,j_dof) == 0)
                    F_e1e2(i,j) = delta_e*l_e_2D(i)*l_e_2D(j)*phi(edge_surface_def(i,2),edge_surface_def(j,1))*M(edge_surface_def(i,1),edge_surface_def(j,2));
                end
                i_dof = 3+i;
                j_dof = 3+j;
                if i_dof==j_dof || (Ports_local_DOF_on_Wall(n,i_dof) == 0 && Ports_local_DOF_on_Wall(n,j_dof) == 0)
                    F_e2e2(i,j) = delta_e*l_e_2D(i)*l_e_2D(j)*phi(edge_surface_def(i,1),edge_surface_def(j,1))*M(edge_surface_def(i,2),edge_surface_def(j,2));
                end 
            end
        end

        for i = 1:3
            for j = 1:1
                i_dof = i;
                j_dof = 6+j;
                if i_dof==j_dof || (Ports_local_DOF_on_Wall(n,i_dof) == 0 && Ports_local_DOF_on_Wall(n,j_dof) == 0)
                    F_e1f1(i,j) = delta_e*l_e_2D(i)*( phi(edge_surface_def(i,2),face_surface_def(j,3))*N(edge_surface_def(i,1),face_surface_def(j,1),face_surface_def(j,2))...
                                             - phi(edge_surface_def(i,2),face_surface_def(j,2))*N(edge_surface_def(i,1),face_surface_def(j,1),face_surface_def(j,3)) );
                end
                i_dof = 3+i;
                j_dof = 6+j;
                if i_dof==j_dof || (Ports_local_DOF_on_Wall(n,i_dof) == 0 && Ports_local_DOF_on_Wall(n,j_dof) == 0)
                    F_e2f1(i,j) = delta_e*l_e_2D(i)*( phi(edge_surface_def(i,1),face_surface_def(j,3))*N(edge_surface_def(i,2),face_surface_def(j,1),face_surface_def(j,2))...
                                             - phi(edge_surface_def(i,1),face_surface_def(j,2))*N(edge_surface_def(i,2),face_surface_def(j,1),face_surface_def(j,3)) );
                end
                i_dof = i;
                j_dof = 7+j;
                if i_dof==j_dof || (Ports_local_DOF_on_Wall(n,i_dof) == 0 && Ports_local_DOF_on_Wall(n,j_dof) == 0)
                    F_e1f2(i,j) = delta_e*l_e_2D(i)*( phi(edge_surface_def(i,2),face_surface_def(j,3))*N(edge_surface_def(i,1),face_surface_def(j,1),face_surface_def(j,2))...
                                             - phi(edge_surface_def(i,2),face_surface_def(j,1))*N(edge_surface_def(i,1),face_surface_def(j,2),face_surface_def(j,3)) );   
                end
                i_dof = 3+i;
                j_dof = 7+j;
                if i_dof==j_dof || (Ports_local_DOF_on_Wall(n,i_dof) == 0 && Ports_local_DOF_on_Wall(n,j_dof) == 0)
                    F_e2f2(i,j) = delta_e*l_e_2D(i)*( phi(edge_surface_def(i,1),face_surface_def(j,3))*N(edge_surface_def(i,2),face_surface_def(j,1),face_surface_def(j,2))...
                                             - phi(edge_surface_def(i,1),face_surface_def(j,1))*N(edge_surface_def(i,2),face_surface_def(j,2),face_surface_def(j,3)) );                                    
                end
            end
        end

        for i = 1:1
            for j = 1:1   
            	i_dof = 6+i;
                j_dof = 6+j;
                if i_dof==j_dof || (Ports_local_DOF_on_Wall(n,i_dof) == 0 && Ports_local_DOF_on_Wall(n,j_dof) == 0)
                    F_f1f1(i,j) = delta_e*( phi(face_surface_def(i,3),face_surface_def(j,3))*P(face_surface_def(i,1),face_surface_def(i,2),face_surface_def(j,1),face_surface_def(j,2)) ...
                                      - phi(face_surface_def(i,3),face_surface_def(j,2))*P(face_surface_def(i,1),face_surface_def(i,2),face_surface_def(j,1),face_surface_def(j,3)) ...
                                      - phi(face_surface_def(i,2),face_surface_def(j,3))*P(face_surface_def(i,1),face_surface_def(i,3),face_surface_def(j,1),face_surface_def(j,2)) ...                    
                                      + phi(face_surface_def(i,2),face_surface_def(j,2))*P(face_surface_def(i,1),face_surface_def(i,3),face_surface_def(j,1),face_surface_def(j,3)) );
                end
                i_dof = 6+i;
                j_dof = 7+j;
                if i_dof==j_dof || (Ports_local_DOF_on_Wall(n,i_dof) == 0 && Ports_local_DOF_on_Wall(n,j_dof) == 0)
                    F_f1f2(i,j) = delta_e*( phi(face_surface_def(i,3),face_surface_def(j,3))*P(face_surface_def(i,1),face_surface_def(i,2),face_surface_def(j,1),face_surface_def(j,2)) ...
                                      - phi(face_surface_def(i,3),face_surface_def(j,1))*P(face_surface_def(i,1),face_surface_def(i,2),face_surface_def(j,2),face_surface_def(j,3)) ...
                                      - phi(face_surface_def(i,2),face_surface_def(j,3))*P(face_surface_def(i,1),face_surface_def(i,3),face_surface_def(j,1),face_surface_def(j,2)) ...                    
                                      + phi(face_surface_def(i,2),face_surface_def(j,1))*P(face_surface_def(i,1),face_surface_def(i,3),face_surface_def(j,2),face_surface_def(j,3)) ); 
                end
                i_dof = 7+i;
                j_dof = 7+j;
                if i_dof==j_dof || (Ports_local_DOF_on_Wall(n,i_dof) == 0 && Ports_local_DOF_on_Wall(n,j_dof) == 0)
                    F_f2f2(i,j) = delta_e*( phi(face_surface_def(i,3),face_surface_def(j,3))*P(face_surface_def(i,1),face_surface_def(i,2),face_surface_def(j,1),face_surface_def(j,2)) ...
                                      - phi(face_surface_def(i,3),face_surface_def(j,1))*P(face_surface_def(i,1),face_surface_def(i,2),face_surface_def(j,2),face_surface_def(j,3)) ...
                                      - phi(face_surface_def(i,1),face_surface_def(j,3))*P(face_surface_def(i,2),face_surface_def(i,3),face_surface_def(j,1),face_surface_def(j,2)) ...                    
                                      + phi(face_surface_def(i,1),face_surface_def(j,1))*P(face_surface_def(i,2),face_surface_def(i,3),face_surface_def(j,2),face_surface_def(j,3)) );                           
                end
            end
        end

        % F is also symmetrical
        F_e2e1 =  F_e1e2';
        F_f1e1 =  F_e1f1';
        F_f1e2 =  F_e2f1';
        F_f2e1 =  F_e1f2';
        F_f2e2 =  F_e2f2';
        F_f2f1 =  F_f1f2';

        F_2D = [F_e1e1 F_e1e2 F_e1f1 F_e1f2;
             F_e2e1 F_e2e2 F_e2f1 F_e2f2;
             F_f1e1 F_f1e2 F_f1f1 F_f1f2;
             F_f2e1 F_f2e2 F_f2f1 F_f2f2];

        for i = 1:dofs_per_face
            for j = 1:dofs_per_face
                global_n = global_n + 1;
                global_i(global_n) = dofs_on_ports(n,i);
                global_j(global_n) = dofs_on_ports(n,j);
                global_B_value(global_n) = F_2D(i,j); 
            end
        end
    end
    global_B = sparse(global_i,global_j,global_B_value,dofs_global, dofs_global);
    
end

