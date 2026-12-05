function [global_rhs_1 ] = calculate_global_rhs(intTri_port1,dofs_global,port_var_for_global)
%     global dofs_per_face
%     global dofs_global
%     global face_on_port1
%     global dofs_global_indices_on_port1
%     global Port1_local_DOF_on_Wall
    
    dofs_per_cell = 20;
    dofs_per_face = 8;
    face_on_port1 = port_var_for_global.face_on_port1;
    dofs_global_indices_on_port1 = port_var_for_global.dofs_global_indices_on_port1;
    Port1_local_DOF_on_Wall = port_var_for_global.Port1_local_DOF_on_Wall;
    
    % The specific formulas to calculate the local rhs can be
    % found in powerpoint: "20180703_Derivations for B and b.pptx"
    global_i= zeros(face_on_port1*dofs_per_face,1);
    global_rhs_value = zeros(face_on_port1*dofs_per_face,1);
    global_n = 0;
    for f = 1:face_on_port1
        global_dof_indices = dofs_global_indices_on_port1(f,:);
        for i = 1:dofs_per_face
            global_n = global_n + 1;
            global_i(global_n) = global_dof_indices(i);
            if Port1_local_DOF_on_Wall(f,i) == 0
                global_rhs_value(global_n) = 2.0*intTri_port1(f,i); 
            end
        end
    end
    global_rhs_1 = sparse(global_i,1,global_rhs_value,dofs_global, 1);
end

