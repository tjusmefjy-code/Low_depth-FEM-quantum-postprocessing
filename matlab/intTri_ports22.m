function intTri_port = intTri_ports22(vlists, Nodes,WG_a)

% global WG_a
% global edge_surface_def
% global face_surface_def
% global dofs_per_face

edge_surface_def = [1 2;
                    1 3;
                    2 3];
face_surface_def = [1 2 3];        

dofs_per_cell = 20;
dofs_per_face = 8;

intTri_port = zeros(1, dofs_per_face);

% integration on port 1
l_e_2D = [norm(Nodes(vlists(1),:) - Nodes(vlists(2),:)) norm(Nodes(vlists(1),:) - Nodes(vlists(3),:)) norm(Nodes(vlists(2),:) - Nodes(vlists(3),:))];
a_e_2D = zeros(3,1);
b_e_2D = zeros(3,1);
c_e_2D = zeros(3,1);

% Refer to Page 5, Chapter4 in Jin's book
a_e_2D(1) = Nodes(vlists(2),1)*Nodes(vlists(3),2) - Nodes(vlists(2),2)*Nodes(vlists(3),1);
a_e_2D(2) = Nodes(vlists(3),1)*Nodes(vlists(1),2) - Nodes(vlists(3),2)*Nodes(vlists(1),1);
a_e_2D(3) = Nodes(vlists(1),1)*Nodes(vlists(2),2) - Nodes(vlists(1),2)*Nodes(vlists(2),1);

b_e_2D(1) = Nodes(vlists(2),2) - Nodes(vlists(3),2);
b_e_2D(2) = Nodes(vlists(3),2) - Nodes(vlists(1),2);
b_e_2D(3) = Nodes(vlists(1),2) - Nodes(vlists(2),2);

c_e_2D(1) = Nodes(vlists(3),1) - Nodes(vlists(2),1);
c_e_2D(2) = Nodes(vlists(1),1) - Nodes(vlists(3),1);
c_e_2D(3) = Nodes(vlists(2),1) - Nodes(vlists(1),1);  

delta_e = (b_e_2D(1)*c_e_2D(2) - b_e_2D(2)*c_e_2D(1))/2;

a_e_2D = a_e_2D/2/delta_e;
b_e_2D = b_e_2D/2/delta_e;
c_e_2D = c_e_2D/2/delta_e;

Vertices_2D = [ Nodes(vlists(1),1:2);
                Nodes(vlists(2),1:2);
                Nodes(vlists(3),1:2)]; 

% for B_e1_i, i = 1,2,3
for i = 1:3
    f_xy = @(x,y)( l_e_2D(i)*( a_e_2D(edge_surface_def(i,1)) + b_e_2D(edge_surface_def(i,1))*x + c_e_2D(edge_surface_def(i,1))*y) ...
                            * c_e_2D(edge_surface_def(i,2)) ...
                            .*sin(pi*x/WG_a) );
    intTri_port(1,i) = intTri(f_xy, Vertices_2D);    
end
% for B_e2_i, i = 1,2,3
for i = 4:6
    f_xy = @(x,y)( l_e_2D(i-3)*( a_e_2D(edge_surface_def(i-3,2)) + b_e_2D(edge_surface_def(i-3,2))*x + c_e_2D(edge_surface_def(i-3,2))*y) ...
                              * c_e_2D(edge_surface_def(i-3,1)) ...
                              .*sin(pi*x/WG_a) ); 
    intTri_port(1,i) = intTri(f_xy, Vertices_2D);
end
% for B_f1_i, i = 1
i = 7;
f_xy = @(x,y)(( (a_e_2D(face_surface_def(i-6,1)) + b_e_2D(face_surface_def(i-6,1))*x + c_e_2D(face_surface_def(i-6,1))*y) ...
              .* (a_e_2D(face_surface_def(i-6,2)) + b_e_2D(face_surface_def(i-6,2))*x + c_e_2D(face_surface_def(i-6,2))*y) ...
              * c_e_2D(face_surface_def(i-6,3)) ...
              - (a_e_2D(face_surface_def(i-6,1)) + b_e_2D(face_surface_def(i-6,1))*x + c_e_2D(face_surface_def(i-6,1))*y) ...
              .* (a_e_2D(face_surface_def(i-6,3)) + b_e_2D(face_surface_def(i-6,3))*x + c_e_2D(face_surface_def(i-6,3))*y) ...
              * c_e_2D(face_surface_def(i-6,2)) ).*sin(pi*x/WG_a) );   
intTri_port(1,i) = intTri(f_xy, Vertices_2D);      
% for B_f2_i, i = 1
i = 8;
f_xy = @(x,y)(( (a_e_2D(face_surface_def(i-7,1)) + b_e_2D(face_surface_def(i-7,1))*x + c_e_2D(face_surface_def(i-7,1))*y) ...
              .* (a_e_2D(face_surface_def(i-7,2)) + b_e_2D(face_surface_def(i-7,2))*x + c_e_2D(face_surface_def(i-7,2))*y) ...
              * c_e_2D(face_surface_def(i-7,3)) ...
              - (a_e_2D(face_surface_def(i-7,2)) + b_e_2D(face_surface_def(i-7,2))*x + c_e_2D(face_surface_def(i-7,2))*y) ...
              .* (a_e_2D(face_surface_def(i-7,3)) + b_e_2D(face_surface_def(i-7,3))*x + c_e_2D(face_surface_def(i-7,3))*y) ...
              * c_e_2D(face_surface_def(i-7,1)) ).*sin(pi*x/WG_a) ); 
intTri_port(1,i) = intTri(f_xy, Vertices_2D);           
end

function r = intTri(f, Vertices)
    % f: integrand
    % Vertices: three points of a triangle
    % r: integration of f over the triangle
    p1 = Vertices(1,:);
    p2 = Vertices(2,:);
    p3 = Vertices(3,:);

    detJ = abs((p2(1)-p1(1))*(p3(2)-p1(2))-(p3(1)-p1(1))*(p2(2)-p1(2)));
    ftilda = @(u,v) f(p1(1)+u*(p2(1)-p1(1))+v*(p3(1)-p1(1)), p1(2)+u*(p2(2)-p1(2))+v*(p3(2)-p1(2)));

    fy = @(x) 1-x;
    r = detJ * integral2(ftilda, 0,1, 0,fy);
end