#define _CRT_SECURE_NO_WARNINGS
#define STB_IMAGE_IMPLEMENTATION

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#include <GLAD/glad.h>
#include <GLFW/glfw3.h>

#include "stb_image.h"

// ---------- Configuration ----------
const int WINDOW_WIDTH = 1280;
const int WINDOW_HEIGHT = 768;
const char *WINDOW_TITLE = "CPS511 Assignment 1";

// Ground mesh grid size
const int GROUND_ROWS = 50;
const int GROUND_COLS = 50;
const float GROUND_SIZE = 40.0f;

const int WATER_SEGMENTS = 100;
const float WATER_WIDTH = 20.0f;

// Sine parameters (shared)
float sine_amplitude = 2.0f;
float sine_frequency = 0.5f;
float sine_speed = 1.5f;

const float BLEND_DURATION = 0.5f;

// ---------- Animation state ----------
double start_time = 0.0;
double last_time = 0.0;

enum TargetState {
    MOVING_RIGHT,
    ROTATING_AND_DISAPPEAR,
    MOVING_LEFT,
    ROTATING_BACK
};

struct Target
{
    float target_x = 8.0f;
    float target_speed = 4.0f;
    float target_y = 2.0f;
    float target_rotation_angle = 0.0f;
    int flip_requested = 0;
    int is_flipped = 0;
    float flip_anim = 0.0f;
    TargetState target_state;
    float target_y_blending = 0.0f;
};

const int MAX_TARGETS = 5;
Target targets[MAX_TARGETS];
GLuint targetTextureID;

const float FLIP_DURATION = 0.15f;
const float BOOTH_RIGHT  = -10.0f;
const float BOOTH_LEFT = 10.0f;

// Camera
const float CAM_AZIMUTH   = 180.0f;
const float CAM_ELEVATION = 10.0f;
const float CAM_DISTANCE  = 30.0f;
const float CAM_DIST_MIN = 10.0f;
const float CAM_DIST_MAX = 80.0f;

float gun_x_offset = 0.0f;
float gun_y_offset = 0.0f;
const float GUN_X_LIMIT = 10.0f;
const float GUN_Y_LIMIT =  4.0f;

// ---------- Bullet state & Collision Constants ----------
const int MAX_BULLETS = 10;
const float BULLET_SPEED = 30.0f;
const float BULLET_LIFETIME = 1.5f;
const float BULLET_RADIUS = 0.12f; // Size of the bullet model
const float TARGET_BULLSEYE_RADIUS = 1.5f; // From draw_round_target_body
const float TARGET_RADIUS_SQ = TARGET_BULLSEYE_RADIUS * TARGET_BULLSEYE_RADIUS;

struct Bullet
{
    float x, y, z;
    float vx, vy, vz;
    double time_born;
    int active = 0;
};

Bullet bullets[MAX_BULLETS];

// Mouse stuff
int left_mouse_down = 0;
int right_mouse_down = 0;
double mouse_last_x = 0.0, mouse_last_y = 0.0;
bool cursor_locked = true;

// GLFW window
GLFWwindow *window = 0;

// ---------- Ground VBO/Shader ----------
GLuint groundVAO = 0;
GLuint groundVBO = 0;
GLuint groundEBO = 0;
int groundIndexCount = 0;
GLuint groundShaderProgram = 0;
GLuint groundTextureID = 0;
GLuint groundNormalID = 0;
GLuint groundDispID = 0;
GLuint groundRoughnessID = 0;
GLuint groundMetallicID = 0;
GLuint groundAOID = 0;

//----------- Skybox VBO/Shader ------------------
GLuint skyboxVAO = 0, skyboxVBO = 0;
GLuint skyboxShaderProgram = 0;
GLuint skyboxCubemap = 0;

// ---------- Textured OBJ Mesh ----------
typedef struct {
    GLuint vbo;
    GLuint vertex_count;
    GLuint texture_id;
    float bbox_min[3], bbox_max[3];
} Mesh;

Mesh boothMesh = {0,0,0, {0,0,0}, {0,0,0}};
Mesh gunMesh   = {0,0,0, {0,0,0}, {0,0,0}};
bool show_booth = true;

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

static GLuint compile_shader(const char *src, GLenum type) {
    GLuint shader = glCreateShader(type);
    glShaderSource(shader, 1, &src, 0);
    glCompileShader(shader);
    GLint ok = 0;
    glGetShaderiv(shader, GL_COMPILE_STATUS, &ok);
    return shader;
}

static GLuint create_skybox_shader_program(void) {
    const char *vs = 
        "#version 330 core\n"
        "layout(location = 0) in vec3 aPos;\n"
        "out vec3 vTexCoord;\n"
        "uniform mat4 uView;\n"
        "uniform mat4 uProj;\n"

        "void main(){\n"
        "    vTexCoord = aPos;\n"
        "    vec4 pos = uProj * uView * vec4(aPos, 1.0);\n"
        "    gl_Position = pos.xyww;     // keep skybox at infinity\n"
        "}";

    const char *fs =
        "#version 330 core\n"
        "in vec3 vTexCoord;\n"
        "out vec4 FragColor;\n"
        "uniform samplerCube uSkybox;\n"

        "void main(){\n"
        "    FragColor = texture(uSkybox, vTexCoord);\n"
        "}";

    GLuint vsObj = compile_shader(vs, GL_VERTEX_SHADER);
    GLuint fsObj = compile_shader(fs, GL_FRAGMENT_SHADER);
    // (Standard error checking logic follows...)
    if (!vsObj || !fsObj) return 0;
    GLuint prg = glCreateProgram();
    glAttachShader(prg, vsObj);
    glAttachShader(prg, fsObj);
    glLinkProgram(prg);
    GLint ok = 0;
    glGetProgramiv(prg, GL_LINK_STATUS, &ok);
    if (!ok) {
        char buf[1024];
        glGetProgramInfoLog(prg, 1023, 0, buf);
        fprintf(stderr, "Program link error: %s\n", buf);
        glDeleteProgram(prg);
        return 0;
    }
    glDeleteShader(vsObj);
    glDeleteShader(fsObj);
    return prg;
}

static GLuint create_ground_shader_program(void) {
    const char *vs =
        "#version 330 core\n"
        "layout(location=0) in vec3 aPos;\n"
        "layout(location=1) in vec3 aNormal;\n"
        "layout(location=2) in vec2 aTexCoord;\n"
        "layout(location=3) in vec3 aTangent;\n"

        "uniform mat4 uModelViewProj;\n"
        "uniform mat4 uModelView;\n" // NEW: Need View Matrix for lighting
        "uniform sampler2D uDispMap;\n"
        "uniform float uDispScale;\n"   
        
        "out vec3 vFragPosView;\n" // Output in View Space
        "out vec2 vTexCoord;\n"
        "out mat3 TBN;\n" 
        
        "void main(){\n"
        "   vTexCoord = aTexCoord;\n"
        
        //  1. Displacement (in Object Space)
        "   float h = 1.0 - texture(uDispMap, aTexCoord).r;\n"
        "   vec3 pos = aPos + aNormal * (h * uDispScale);\n" 
        
        //  2. Transform Position to View Space
        //  This allows us to measure distance to the camera easily (Camera is 0,0,0 in View Space)
        "   vFragPosView = vec3(uModelView * vec4(pos, 1.0));\n"
        
        //  3. TBN Matrix in View Space
        //  We transform the Tangent and Normal into View Space so lighting matches
        "   vec3 T = normalize(mat3(uModelView) * aTangent);\n"
        "   vec3 N = normalize(mat3(uModelView) * aNormal);\n"
        "   vec3 B = normalize(cross(N, T));\n" 
        "   TBN = mat3(T, B, N);\n"
        
        "   gl_Position = uModelViewProj * vec4(pos, 1.0);\n"
        "}\n";

    const char *fs =
        "#version 330 core\n"
        "in vec3 vFragPosView;\n"
        "in vec2 vTexCoord;\n"
        "in mat3 TBN;\n"
        
        "uniform samplerCube uSkyEnvMap;\n"
        "uniform sampler2D uGroundTex;\n"
        "uniform sampler2D uNormalMap;\n"
        "uniform sampler2D uRoughnessMap;\n"
        "uniform sampler2D uMetallicMap;\n"
        "uniform sampler2D uAOMap;\n"
        
        "uniform vec3 uLightPosView;\n" // NEW: Light position in View Space
        
        "out vec4 FragColor;\n"
        
        "void main(){\n"
        //  1. Sample Textures
        "   vec3 albedo = texture(uGroundTex, vTexCoord).rgb;\n"
        "   float roughness = texture(uRoughnessMap, vTexCoord).r;\n"
        "   float metallic  = texture(uMetallicMap, vTexCoord).r;\n"
        "   float ao        = texture(uAOMap, vTexCoord).r;\n"
        
        //  2. Normal Mapping
        "   vec3 normal = texture(uNormalMap, vTexCoord).rgb;\n"
        "   normal = normal * 2.0 - 1.0;\n"
        "   normal = normalize(TBN * normal);\n" 
        
        //  3. Lighting Vectors (All in View Space)
        //  View Direction is simply vector towards 0,0,0 (Camera)
        "   vec3 viewDir = normalize(-vFragPosView);\n"
        //  Light Direction is vector from Surface to Light
        "   vec3 lightDir = normalize(uLightPosView - vFragPosView);\n"
        "   vec3 halfwayDir = normalize(lightDir + viewDir);\n"

        //  4. PBR Lighting Calculation
        "   float ambientStrength = 0.1;\n"
        "   vec3 ambient = ambientStrength * albedo * ao;\n"
  
        "   float diff = max(dot(normal, lightDir), 0.0);\n"
        "   vec3 diffuse = diff * albedo * (1.0 - metallic);\n"
        
        "   float shininess = (1.0 - roughness) * 64.0;\n"
        "   float spec = pow(max(dot(normal, halfwayDir), 0.0), shininess);\n"
        "   spec = spec / (spec + 1.0);\n"
        "   vec3 specularColor = mix(vec3(1.0), albedo, metallic);\n"
        "   vec3 specular = spec * specularColor * 1.0;\n" // Increased intensity

        "   vec3 result = ambient + diffuse + specular;\n"
        "   vec3 R = reflect(-viewDir, normal);\n"
        "   vec3 envColor = texture(uSkyEnvMap, R).rgb;\n"
        "   float reflectivity = 1.0 - roughness;\n"
        "   result += envColor * reflectivity;\n"
        "   FragColor = vec4(result, 1.0);\n"
        "}\n";

    GLuint vsObj = compile_shader(vs, GL_VERTEX_SHADER);
    GLuint fsObj = compile_shader(fs, GL_FRAGMENT_SHADER);
    // (Standard error checking logic follows...)
    if (!vsObj || !fsObj) return 0;
    GLuint prg = glCreateProgram();
    glAttachShader(prg, vsObj);
    glAttachShader(prg, fsObj);
    glLinkProgram(prg);
    GLint ok = 0;
    glGetProgramiv(prg, GL_LINK_STATUS, &ok);
    if (!ok) {
        char buf[1024];
        glGetProgramInfoLog(prg, 1023, 0, buf);
        fprintf(stderr, "Program link error: %s\n", buf);
        glDeleteProgram(prg);
        return 0;
    }
    glDeleteShader(vsObj);
    glDeleteShader(fsObj);
    return prg;
}

static void create_skybox_vbo(void)
{
    float skyboxVertices[] = {
        // positions          
        -1,  1, -1,  -1, -1, -1,   1, -1, -1,
         1, -1, -1,   1,  1, -1,  -1,  1, -1,

        -1, -1,  1,  -1, -1, -1,  -1,  1, -1,
        -1,  1, -1,  -1,  1,  1,  -1, -1,  1,

         1, -1, -1,   1, -1,  1,   1,  1,  1,
         1,  1,  1,   1,  1, -1,   1, -1, -1,

        -1, -1,  1,  -1,  1,  1,   1,  1,  1,
         1,  1,  1,   1, -1,  1,  -1, -1,  1,

        -1,  1, -1,   1,  1, -1,   1,  1,  1,
         1,  1,  1,  -1,  1,  1,  -1,  1, -1,

        -1, -1, -1,  -1, -1,  1,   1, -1, -1,
         1, -1, -1,  -1, -1,  1,   1, -1,  1
    };

    glGenVertexArrays(1, &skyboxVAO);
    glGenBuffers(1, &skyboxVBO);
    glBindVertexArray(skyboxVAO);

    glBindBuffer(GL_ARRAY_BUFFER, skyboxVBO);
    glBufferData(GL_ARRAY_BUFFER, sizeof(skyboxVertices), skyboxVertices, GL_STATIC_DRAW);

    glEnableVertexAttribArray(0);
    glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 3*sizeof(float), (void*)0);

    glBindVertexArray(0);
}

static void create_ground_vbo(void) {
    int rows = GROUND_ROWS;
    int cols = GROUND_COLS;
    int vertCount = (rows+1) * (cols+1);
    int idxCount = rows * cols * 6;
    groundIndexCount = idxCount;

    // Stride increased: Pos(3) + Norm(3) + UV(2) + Tangent(3) = 11 floats
    float *vertices = (float*)malloc(sizeof(float) * vertCount * 11); 
    unsigned int *indices = (unsigned int*)malloc(sizeof(unsigned int) * idxCount);

    int vi = 0;
    for (int r = 0; r <= rows; ++r) {
        for (int c = 0; c <= cols; ++c) {
            float x = ((float)c / cols - 0.5f) * GROUND_SIZE;
            float z = ((float)r / rows - 0.5f) * GROUND_SIZE;
            float y = 0.0f;
            
            float u = (float)c / cols * 5.0f; 
            float v = (float)r / rows * 5.0f; 
            
            // Position
            vertices[vi++] = x; vertices[vi++] = y; vertices[vi++] = z;
            // Normal (Up)
            vertices[vi++] = 0.0f; vertices[vi++] = 1.0f; vertices[vi++] = 0.0f;
            // TexCoord
            vertices[vi++] = u; vertices[vi++] = v;
            // NEW: Tangent (Pointing along X for a flat plane)
            vertices[vi++] = 1.0f; vertices[vi++] = 0.0f; vertices[vi++] = 0.0f;
        }
    }

    // Indices generation (unchanged)
    int ii = 0;
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int v00 = r * (cols + 1) + c;
            int v10 = (r+1) * (cols + 1) + c;
            int v01 = r * (cols + 1) + (c+1);
            int v11 = (r+1) * (cols + 1) + (c+1);
            indices[ii++] = v00; indices[ii++] = v10; indices[ii++] = v11;
            indices[ii++] = v00; indices[ii++] = v11; indices[ii++] = v01;
        }
    }

    glGenVertexArrays(1, &groundVAO);
    glGenBuffers(1, &groundVBO);
    glGenBuffers(1, &groundEBO);

    glBindVertexArray(groundVAO);
    glBindBuffer(GL_ARRAY_BUFFER, groundVBO);
    glBufferData(GL_ARRAY_BUFFER, sizeof(float) * vertCount * 11, vertices, GL_STATIC_DRAW);

    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, groundEBO);
    glBufferData(GL_ELEMENT_ARRAY_BUFFER, sizeof(unsigned int) * idxCount, indices, GL_STATIC_DRAW);

    // Pointers
    size_t stride = sizeof(float) * 11;
    // 0: Pos
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, stride, (void*)(0));
    // 1: Normal
    glEnableVertexAttribArray(1);
    glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, stride, (void*)(sizeof(float)*3));
    // 2: UV
    glEnableVertexAttribArray(2);
    glVertexAttribPointer(2, 2, GL_FLOAT, GL_FALSE, stride, (void*)(sizeof(float)*6));
    // 3: Tangent (NEW)
    glEnableVertexAttribArray(3);
    glVertexAttribPointer(3, 3, GL_FLOAT, GL_FALSE, stride, (void*)(sizeof(float)*8));

    glBindVertexArray(0);
    free(vertices); free(indices);
}

GLuint loadCubemap(const char* faces[6])
{
    GLuint texID;
    glGenTextures(1, &texID);
    glBindTexture(GL_TEXTURE_CUBE_MAP, texID);

    int w, h, channels;
    for (unsigned int i = 0; i < 6; i++)
    {
        unsigned char* data = stbi_load(faces[i], &w, &h, &channels, 3);
        if (!data)
        {
            printf("Failed to load cubemap face: %s\n", faces[i]);
            continue;
        }

        glTexImage2D(GL_TEXTURE_CUBE_MAP_POSITIVE_X + i,
            0, GL_RGB, w, h, 0, GL_RGB, GL_UNSIGNED_BYTE, data);

        stbi_image_free(data);
    }

    glTexParameteri(GL_TEXTURE_CUBE_MAP, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_CUBE_MAP, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_CUBE_MAP, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_CUBE_MAP, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_CUBE_MAP, GL_TEXTURE_WRAP_R, GL_CLAMP_TO_EDGE);

    return texID;
}

static void draw_skybox()
{
    glDepthFunc(GL_LEQUAL); // allow skybox to draw at depth 1.0
    glUseProgram(skyboxShaderProgram);

    float view[16], proj[16];
    glGetFloatv(GL_MODELVIEW_MATRIX, view);
    glGetFloatv(GL_PROJECTION_MATRIX, proj);

    // remove translation from view matrix
    view[12] = view[13] = view[14] = 0;

    glUniformMatrix4fv(glGetUniformLocation(skyboxShaderProgram, "uView"), 1, GL_FALSE, view);
    glUniformMatrix4fv(glGetUniformLocation(skyboxShaderProgram, "uProj"), 1, GL_FALSE, proj);

    glBindVertexArray(skyboxVAO);
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_CUBE_MAP, skyboxCubemap);
    glUniform1i(glGetUniformLocation(skyboxShaderProgram, "uSkybox"), 0);

    glDrawArrays(GL_TRIANGLES, 0, 36);
    glBindVertexArray(0);

    glDepthFunc(GL_LESS);
}

GLuint create_target_texture(int size)
{
    // Must be square, e.g. 256, 512, 1024
    unsigned char* tex = (unsigned char *)malloc(size * size * 3);
    if (!tex) return 0;

    float cx = size * 0.5f;
    float cy = size * 0.5f;
    float radiusMax = size * 0.5f;

    for (int y = 0; y < size; y++) {
        for (int x = 0; x < size; x++) {

            float dx = x - cx;
            float dy = y - cy;
            float dist = sqrtf(dx*dx + dy*dy) / radiusMax;  // normalized 0..1

            // Decide ring color based on distance
            // 0.0–1.0 covers the whole disk
            int ringIndex = (int)(dist * 6.0f);  // 6 rings: R W R W R center

            unsigned char r, g, b;

            if (dist > 1.0f) {
                // outside the circle → transparent or black edge
                r = g = b = 0;
            } else {
                // alternating red and white rings
                if (ringIndex % 2 == 0) {
                    // Red ring
                    r = 255; g = 0; b = 0;
                } else {
                    // White ring
                    r = g = b = 255;
                }
            }

            int idx = (y * size + x) * 3;
            tex[idx + 0] = r;
            tex[idx + 1] = g;
            tex[idx + 2] = b;
        }
    }

    GLuint texID;
    glGenTextures(1, &texID);
    glBindTexture(GL_TEXTURE_2D, texID);

    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGB,
                 size, size, 0,
                 GL_RGB, GL_UNSIGNED_BYTE, tex);

    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR_MIPMAP_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);

    // Generate mipmaps
    glGenerateMipmap(GL_TEXTURE_2D);

    free(tex);

    return texID;
}

static void drawDiskTextured(float radius, int slices)
{
    glBegin(GL_TRIANGLE_FAN);

    // Center vertex
    glNormal3f(0, 1, 0);
    glTexCoord2f(0.5f, 0.5f);
    glVertex3f(0, 0, 0);

    // Outer ring
    for (int i = 0; i <= slices; ++i) {
        float a = (float)i / slices * (2.0f * M_PI);
        float x = cosf(a);
        float z = sinf(a);

        // Disk position
        glVertex3f(x * radius, 0, z * radius);

        // UV coordinates (project circle into square texture)
        glTexCoord2f(
            0.5f + 0.5f * x,
            0.5f + 0.5f * z
        );
    }

    glEnd();
}

static void drawCylinder(float radius, float height, int slices) {
    glBegin(GL_TRIANGLE_STRIP);
    for (int i = 0; i <= slices; ++i) {
        float a = (float)i / slices * 2.0f * M_PI;
        float x = cosf(a) * radius;
        float z = sinf(a) * radius;
        glNormal3f(x, 0, z);
        glVertex3f(x, 0, z);
        glVertex3f(x, height, z);
    }
    glEnd();
    glBegin(GL_TRIANGLE_FAN);
    glNormal3f(0, -1, 0);
    glVertex3f(0, 0, 0);
    for (int i = 0; i <= slices; ++i) {
        float a = (float)i / slices * 2.0f * M_PI;
        glVertex3f(cosf(a)*radius, 0, sinf(a)*radius);
    }
    glEnd();
    glBegin(GL_TRIANGLE_FAN);
    glNormal3f(0, 1, 0);
    glVertex3f(0, height, 0);
    for (int i = 0; i <= slices; ++i) {
        float a = (float)i / slices * -2.0f * M_PI;
        glVertex3f(cosf(a)*radius, height, sinf(a)*radius);
    }
    glEnd();
}

static void drawTorus(float rMajor, float rMinor, int sides, int rings) {
    for (int i = 0; i < rings; ++i) {
        float theta = 2.0f * M_PI * (float)i / rings;
        float thetaNext = 2.0f * M_PI * (float)(i+1) / rings;
        glBegin(GL_TRIANGLE_STRIP);
        for (int j = 0; j <= sides; ++j) {
            float phi = 2.0f * M_PI * (float)j / sides;
            float cosPhi = cosf(phi), sinPhi = sinf(phi);
            float x = (rMajor + rMinor * cosPhi) * cosf(theta);
            float z = (rMajor + rMinor * cosPhi) * sinf(theta);
            float y = rMinor * sinPhi;
            float nx = cosPhi * cosf(theta);
            float nz = cosPhi * sinf(theta);
            float ny = sinPhi;
            glNormal3f(nx, ny, nz);
            glVertex3f(x, y, z);
            x = (rMajor + rMinor * cosPhi) * cosf(thetaNext);
            z = (rMajor + rMinor * cosPhi) * sinf(thetaNext);
            glNormal3f(nx, ny, nz);
            glVertex3f(x, y, z);
        }
        glEnd();
    }
}

static void draw_round_target_body(void) {
    const int slices = 48;
    // --- Black outer torus ---
    glColor3f(0.0f, 0.0f, 0.0f);
    drawTorus(1.5f, 0.12f, 12, 48);

    glEnable(GL_TEXTURE_2D);
    glBindTexture(GL_TEXTURE_2D, targetTextureID);
    glColor3f(1, 1, 1);
    drawDiskTextured(1.5, 64);
    glDisable(GL_TEXTURE_2D);
}

static void draw_round_target(void) {
    glPushMatrix();

    // --- Bullseye body ---
    glPushMatrix();
    glRotatef(90.0f, -1.0f, 0.0f, 0.0f);
    draw_round_target_body();
    glPopMatrix();

    // --- Support pole ---
    glPushMatrix();
    glTranslatef(0.0f, -2.0f, 0.0f);
    glColor3f(0.6f, 0.3f, 0.1f);
    drawCylinder(0.12f, 0.5f, 16);
    glPopMatrix();

    // --- Wooden base ---
    glPushMatrix();
    glTranslatef(0.0f, -2.1f, 0.0f);
    glScalef(1.2f, 0.15f, 1.2f);
    glColor3f(0.4f, 0.2f, 0.05f);
    glBegin(GL_QUADS);
    // top
    glNormal3f(0,1,0);
    glVertex3f(-0.5f, 0.5f, -0.5f);
    glVertex3f( 0.5f, 0.5f, -0.5f);
    glVertex3f( 0.5f, 0.5f,  0.5f);
    glVertex3f(-0.5f, 0.5f,  0.5f);
    // bottom
    glNormal3f(0,-1,0);
    glVertex3f(-0.5f,-0.5f, -0.5f);
    glVertex3f(-0.5f,-0.5f,  0.5f);
    glVertex3f( 0.5f,-0.5f,  0.5f);
    glVertex3f( 0.5f,-0.5f, -0.5f);
    // front
    glNormal3f(0,0,1);
    glVertex3f(-0.5f, -0.5f, 0.5f);
    glVertex3f( 0.5f, -0.5f, 0.5f);
    glVertex3f( 0.5f,  0.5f, 0.5f);
    glVertex3f(-0.5f,  0.5f, 0.5f);
    // back
    glNormal3f(0,0,-1);
    glVertex3f(-0.5f, -0.5f, -0.5f);
    glVertex3f(-0.5f,  0.5f, -0.5f);
    glVertex3f( 0.5f,  0.5f, -0.5f);
    glVertex3f( 0.5f, -0.5f, -0.5f);
    // left
    glNormal3f(-1,0,0);
    glVertex3f(-0.5f, -0.5f, -0.5f);
    glVertex3f(-0.5f, -0.5f,  0.5f);
    glVertex3f(-0.5f,  0.5f,  0.5f);
    glVertex3f(-0.5f,  0.5f, -0.5f);
    // right
    glNormal3f(1,0,0);
    glVertex3f(0.5f, -0.5f, -0.5f);
    glVertex3f(0.5f,  0.5f, -0.5f);
    glVertex3f(0.5f,  0.5f,  0.5f);
    glVertex3f(0.5f, -0.5f,  0.5f);
    glEnd();
    glPopMatrix();
    glPopMatrix(); // overall target
}

// Use a simple cylinder to represent the bullet
static void draw_bullet(void) {
    glColor3f(1.0f, 1.0f, 0.0f); // Yellow bullet
    drawCylinder(BULLET_RADIUS, BULLET_RADIUS * 3.0f, 8); // Simple cylinder shape
}

// Function to update bullet positions and check for collisions
static void update_bullets(double t, double dt) {
    for (int i = 0; i < MAX_BULLETS; i++) {
        Bullet *b = &bullets[i];
        if (!b->active) continue;

        // 1. Update bullet position
        b->x += b->vx * dt;
        b->y += b->vy * dt;
        b->z += b->vz * dt;
        
        if (t - b->time_born > BULLET_LIFETIME || b->z > 15.0f) {
            b->active = 0;
            continue;
        }

        if (b->z < 8.0f || b->z > 12.0f) continue; 
        
        for (int j = 0; j < 5; j++) {
            Target *target = &targets[j];
            
            if (target->is_flipped == 1) continue; 
            
            float target_wx = target->target_x;
            float target_wy = target->target_y + 1.0f;
            float target_wz = 10.0f;
            
            if (b->z < target_wz && (b->z + b->vz * dt) > target_wz) {
                
                // Coordinates of the hit point relative to the target's center of Z-rotation
                // Center of rotation is (target_wx, target_wy - 2.0f, target_wz)
                float r_x = b->x - target_wx;
                float r_y = b->y - (target_wy - 2.0f);
                
                // Inverse Z-rotation to get the hit point in the target's local frame
                float rotation_rad = target->target_rotation_angle * (float)M_PI / 180.0f;
                float cos_r = cosf(-rotation_rad);
                float sin_r = sinf(-rotation_rad);
                
                float hit_x = r_x * cos_r - r_y * sin_r;
                float hit_y = r_x * sin_r + r_y * cos_r;
                
                // The bullseye is centered at (0, 2.0) in the pre-Z-rotation XY plane.
                float final_hit_x = hit_x;
                float final_hit_y = hit_y - 2.0f;

                // Check distance from bullseye center (Point-in-disk check)
                float dist_to_bullseye_center_sq = final_hit_x * final_hit_x + final_hit_y * final_hit_y;

                if (dist_to_bullseye_center_sq < TARGET_RADIUS_SQ) {
                    // HIT! Trigger target flip and deactivate bullet
                    target->flip_requested = 1;
                    b->active = 0; 
                    break; // Stop checking this bullet against other targets
                }
            }
        } // end targets loop
    } // end bullets loop
}

// ---------- Water wave ----------
static void draw_water_wave(float timeSec) {    
    GLfloat waterColor[] = { 0.24f, 0.64f, 0.94f, 1.0f };
    glColor3f(0.24f, 0.64f, 0.94f);
    
    glBegin(GL_TRIANGLE_STRIP);
    for (int i = 0; i <= WATER_SEGMENTS; ++i) {
        float t = (float)i / WATER_SEGMENTS;
        float x = (t - 0.5f) * WATER_WIDTH;
        float phase = sine_frequency * (x + sine_speed * timeSec);
        float yTop = sine_amplitude * sinf(phase);
        glNormal3f(0,1,0);
        glVertex3f(x, yTop, 0.0f);
        glVertex3f(x, -0.4f, 0.0f);
    }
    glEnd();
}

static void update_animation(Target *target, double t, double dt) {
    if (target->flip_requested && target->target_state == MOVING_RIGHT && target->is_flipped == 0) {
        target->flip_anim = 0.0f;
        target->is_flipped = 2;
        target->flip_requested = 0;
    }
    if (target->is_flipped == 2) {
        target->flip_anim -= dt / FLIP_DURATION;
        if (target->flip_anim <= -1.0f) { target->flip_anim = -1.0f; target->is_flipped = 1; }
    } else if (target->is_flipped == -2) {
        target->flip_anim += dt / FLIP_DURATION;
        if (target->flip_anim >= 0.0f) { target->flip_anim = 0.0f; target->is_flipped = 0; }
    }
    // ---------------------------------------------------

    float phase = 2 * sine_frequency * (target->target_x + sine_speed * t);
    float y_sinusoidal = 3.0f + sine_amplitude * sinf(phase);
    
    const float rotation_rate = 180.0f / BLEND_DURATION; 

    switch (target->target_state) {

        case MOVING_RIGHT:
            target->target_x -= target->target_speed * dt;
            target->target_rotation_angle = 0.0f;
            target->target_y_blending = 1.0f;
            target->target_y = 2.0f * (1.0f - target->target_y_blending) + y_sinusoidal * target->target_y_blending;

            if (target->target_x <= BOOTH_RIGHT + 1.5f) {
                target->target_state = ROTATING_AND_DISAPPEAR;
                target->target_rotation_angle = 0.0f;
            }
            break;

        case ROTATING_AND_DISAPPEAR:
            target->target_rotation_angle += rotation_rate * dt;
            
            target->target_y_blending -= dt / BLEND_DURATION;
            if (target->target_y_blending < 0.0f) target->target_y_blending = 0.0f;
            target->target_y = 2.0f * (1.0f - target->target_y_blending) + y_sinusoidal * target->target_y_blending;

            if (target->target_rotation_angle >= 180.0f) {
                target->target_rotation_angle = 180.0f;

                if (target->is_flipped == 1) {
                    target->is_flipped = -2;
                }

                target->target_state = MOVING_LEFT;
            }
            break;

        case MOVING_LEFT:
            target->target_x += target->target_speed * dt;
            target->target_rotation_angle = 180.0f;
            target->target_y_blending = 0.0f;
            target->target_y = 2.0f * (1.0f - target->target_y_blending) + y_sinusoidal * target->target_y_blending;

            if (target->target_x >= BOOTH_LEFT - 1.5f) {
                target->target_state = ROTATING_BACK;
                target->target_rotation_angle = 180.0f;
            }
            break;

        case ROTATING_BACK:
            target->target_rotation_angle += rotation_rate * dt;
            
            target->target_y_blending += dt / BLEND_DURATION;
            if (target->target_y_blending > 1.0f) target->target_y_blending = 1.0f;
            target->target_y = 2.0f * (1.0f - target->target_y_blending) + y_sinusoidal * target->target_y_blending;

            if (target->target_rotation_angle >= 360.0f) {
                target->target_rotation_angle -= 360.0f;
                target->target_state = MOVING_RIGHT;
            }
            break;
    }
}

static void set_fixed_function_camera(void) {
    glMatrixMode(GL_PROJECTION);
    float fovy = 45.0f;
    float aspect = (float)WINDOW_WIDTH / (float)WINDOW_HEIGHT;
    float znear = 0.1f;
    float zfar = 200.0f;
    float f = 1.0f / tanf(fovy * (float)M_PI / 360.0f);
    
    float proj[16] = {0};
    proj[0] = f / aspect;
    proj[5] = f;
    proj[10] = (zfar + znear) / (znear - zfar);
    proj[11] = -1.0f;
    proj[14] = (2.0f * zfar * znear) / (znear - zfar);
    glLoadMatrixf(proj);

    glMatrixMode(GL_MODELVIEW);
    glLoadIdentity();

    float az = CAM_AZIMUTH * (float)M_PI / 180.0f;
    float el = CAM_ELEVATION * (float)M_PI / 180.0f;
    float ex = CAM_DISTANCE * cosf(el) * sinf(az);
    float ey = CAM_DISTANCE * sinf(el);
    float ez = CAM_DISTANCE * cosf(el) * cosf(az);

    float cx = 0.0f, cy = 1.0f, cz = 0.0f;
    float fx = cx - ex, fy = cy - ey, fz = cz - ez;
    float rlf = 1.0f / sqrtf(fx*fx + fy*fy + fz*fz);
    fx *= rlf; fy *= rlf; fz *= rlf;
    float upx = 0.0f, upy = 1.0f, upz = 0.0f;
    float sx = fy*upz - fz*upy;
    float sy = fz*upx - fx*upz;
    float sz = fx*upy - fy*upx;
    float rls = 1.0f / sqrtf(sx*sx + sy*sy + sz*sz);
    sx *= rls; sy *= rls; sz *= rls;
    float ux = sy*fz - sz*fy;
    float uy = sz*fx - sx*fz;
    float uz = sx*fy - sy*fx;

    float view[16] = {
        sx, ux, -fx, 0,
        sy, uy, -fy, 0,
        sz, uz, -fz, 0,
        0,  0,   0,  1
    };
    glMultMatrixf(view);
    glTranslatef(-ex, -ey, -ez);
}

// ---------- Draw ground using shader ----------

static void draw_ground_with_shader(void) {
    float proj[16], mv[16], mvp[16];
    glGetFloatv(GL_PROJECTION_MATRIX, proj);
    glGetFloatv(GL_MODELVIEW_MATRIX, mv);
    
    for (int r=0;r<4;r++) {
        for (int c=0;c<4;c++) {
            float s=0;
            for (int k=0;k<4;k++) s += proj[k*4 + c] * mv[r*4 + k];
            mvp[r*4 + c] = s;
        }
    }

    float lightPosWorld[4] = { 0.0f, 60.0f, 40.0f, 1.0f };
    float lightPosView[3] = { 0, 0, 0 };
    
    for(int r=0; r<3; ++r) {
        lightPosView[r] = 
            mv[r*4+0] * lightPosWorld[0] +
            mv[r*4+1] * lightPosWorld[1] +
            mv[r*4+2] * lightPosWorld[2] +
            mv[r*4+3] * lightPosWorld[3];
    }

    glUseProgram(groundShaderProgram);

    // Uniforms
    glUniformMatrix4fv(glGetUniformLocation(groundShaderProgram, "uModelViewProj"), 1, GL_FALSE, mvp);
    glUniformMatrix4fv(glGetUniformLocation(groundShaderProgram, "uModelView"), 1, GL_FALSE, mv); // NEW
    glUniform3f(glGetUniformLocation(groundShaderProgram, "uLightPosView"), lightPosView[0], lightPosView[1], lightPosView[2]); // NEW
    glUniform1f(glGetUniformLocation(groundShaderProgram, "uDispScale"), 0.1f);
    
    // Bind Textures (Units 0-5)
    glActiveTexture(GL_TEXTURE6);
    glBindTexture(GL_TEXTURE_CUBE_MAP, skyboxCubemap);
    glUniform1i(glGetUniformLocation(groundShaderProgram, "uSkyEnvMap"), 6);
    
    glActiveTexture(GL_TEXTURE0); glBindTexture(GL_TEXTURE_2D, groundTextureID);
    glUniform1i(glGetUniformLocation(groundShaderProgram, "uGroundTex"), 0);

    glActiveTexture(GL_TEXTURE1); glBindTexture(GL_TEXTURE_2D, groundNormalID);
    glUniform1i(glGetUniformLocation(groundShaderProgram, "uNormalMap"), 1);

    glActiveTexture(GL_TEXTURE2); glBindTexture(GL_TEXTURE_2D, groundRoughnessID);
    glUniform1i(glGetUniformLocation(groundShaderProgram, "uRoughnessMap"), 2);

    glActiveTexture(GL_TEXTURE3); glBindTexture(GL_TEXTURE_2D, groundMetallicID);
    glUniform1i(glGetUniformLocation(groundShaderProgram, "uMetallicMap"), 3);

    glActiveTexture(GL_TEXTURE4); glBindTexture(GL_TEXTURE_2D, groundAOID);
    glUniform1i(glGetUniformLocation(groundShaderProgram, "uAOMap"), 4);

    glActiveTexture(GL_TEXTURE5); glBindTexture(GL_TEXTURE_2D, groundDispID);
    glUniform1i(glGetUniformLocation(groundShaderProgram, "uDispMap"), 5);

    // Draw
    glBindVertexArray(groundVAO);
    glDrawElements(GL_TRIANGLES, groundIndexCount, GL_UNSIGNED_INT, 0);
    glBindVertexArray(0);

    // Cleanup
    for(int i=0; i<=5; i++) {
        glActiveTexture(GL_TEXTURE0 + i);
        glBindTexture(GL_TEXTURE_2D, 0);
    }
    glActiveTexture(GL_TEXTURE0); // Reset for fixed function rendering
    glUseProgram(0);
}

// ---------- OBJ loader ----------
static char *get_dirname(const char *path) {
    const char *slash = strrchr(path, '/');
    if (!slash) slash = strrchr(path, '\\');
    if (!slash) return strdup(".");
    int len = (int)(slash - path);
    char *d = (char*)malloc(len+1);
    memcpy(d, path, len); d[len]=0;
    return d;
}

static char *load_texture_from_mtl(const char *mtlpath) {
    FILE *f = fopen(mtlpath, "r");
    if (!f) return 0;
    char line[1024];
    char *dir = get_dirname(mtlpath);
    char *texname = 0;
    while (fgets(line, sizeof(line), f)) {
        if (strncmp(line, "map_Kd", 6) == 0) {
            // map_Kd may be followed by options; simply get last token
            char *tok = strtok(line, " \t\r\n");
            char *last = 0;
            while (tok) { last = tok; tok = strtok(0, " \t\r\n"); }
            if (last && strcmp(last, "map_Kd") != 0) {
                // build path relative to dir
                size_t n = strlen(dir) + 1 + strlen(last) + 1;
                texname = (char*)malloc(n);
                snprintf(texname, n, "%s/%s", dir, last);
                break;
            }
        }
    }
    free(dir);
    fclose(f);
    return texname;
}

static int loadOBJ(const char *filename, Mesh *outMesh) {
    FILE *f = fopen(filename, "r");
    // store vertices, normals, texcoords temporarily
    float *vpos = 0; int vpos_count=0, vpos_cap=0;
    float *vnorm = 0; int vnorm_count=0, vnorm_cap=0;
    float *vtex = 0; int vtex_count=0, vtex_cap=0;

    // store final interleaved vertex data (pos3, norm3, tex2)
    float *out = 0; int out_count=0, out_cap=0;

    char line[2048];
    char mtlfile[512] = {0};
    char *found_texture_path = 0;
    char dirname_buf[512] = {0};
    // derive dirname for relative resources
    {
        const char *slash = strrchr(filename, '/');
        if (!slash) slash = strrchr(filename, '\\');
        if (slash) {
            size_t len = slash - filename;
            if (len < sizeof(dirname_buf)) { memcpy(dirname_buf, filename, len); dirname_buf[len]=0; }
        } else {
            // no dirname provided; default "."
            strcpy(dirname_buf, ".");
        }
    }

    while (fgets(line, sizeof(line), f)) {
        if (line[0] == '#') continue;
        if (strncmp(line, "v ", 2) == 0) {
            float x,y,z;
            if (sscanf(line+2, "%f %f %f", &x,&y,&z) == 3) {
                if (vpos_count+3 > vpos_cap) { vpos_cap = vpos_cap ? vpos_cap*2 : 1024; vpos = (float*)realloc(vpos, sizeof(float)*vpos_cap); }
                vpos[vpos_count++] = x; vpos[vpos_count++] = y; vpos[vpos_count++] = z;
            }
        } else if (strncmp(line, "vn ", 3) == 0) {
            float x,y,z;
            if (sscanf(line+3, "%f %f %f", &x,&y,&z) == 3) {
                if (vnorm_count+3 > vnorm_cap) { vnorm_cap = vnorm_cap ? vnorm_cap*2 : 1024; vnorm = (float*)realloc(vnorm, sizeof(float)*vnorm_cap); }
                vnorm[vnorm_count++] = x; vnorm[vnorm_count++] = y; vnorm[vnorm_count++] = z;
            }
        } else if (strncmp(line, "vt ", 3) == 0) {
            float u,v;
            if (sscanf(line+3, "%f %f", &u,&v) >= 1) {
                if (vtex_count+2 > vtex_cap) { vtex_cap = vtex_cap ? vtex_cap*2 : 1024; vtex = (float*)realloc(vtex, sizeof(float)*vtex_cap); }
                vtex[vtex_count++] = u;
                vtex[vtex_count++] = 1.0f - v;//(v > 0.0f && v <= 1.0f) ? v : v; // keep as-is (OBJ v range can vary)
            }
        } else if (strncmp(line, "f ", 2) == 0) {
            // parse faces: supports v, v/vt, v//vn, v/vt/vn
            // read up to 4 vertex groups; if quad convert to two triangles
            int idx[4][3]; // [i]{v,vt,vn} or 0 if missing
            int nidx = 0;
            char *p = line+2;
            while (*p && nidx < 4) {
                while (*p == ' ' || *p == '\t') ++p;
                if (!*p || *p == '\r' || *p == '\n') break;
                int vi=0, vti=0, vni=0;
                char buf[64]; int bi=0;
                while (*p && *p!=' ' && *p!='\t' && *p!='\r' && *p!='\n') {
                    buf[bi++] = *p; ++p;
                    if (bi+1 >= (int)sizeof(buf)) break;
                }
                buf[bi]=0;
                if (strchr(buf, '/')) {
                    int a,b,c;
                    a=b=c=0;
                    char *s1 = buf;
                    char *s2 = strchr(s1, '/');
                    if (s2) {
                        *s2 = 0; a = atoi(s1);
                        char *s3 = s2+1;
                        char *s4 = strchr(s3, '/');
                        if (s4) {
                            *s4 = 0; b = atoi(s3);
                            c = atoi(s4+1);
                        } else {
                            b = atoi(s3);
                        }
                    }
                    vi = a; vti = b; vni = c;
                } else {
                    vi = atoi(buf);
                }
                idx[nidx][0] = vi;
                idx[nidx][1] = vti;
                idx[nidx][2] = vni;
                ++nidx;
            }
            // triangulate: if nidx==3 => triangle; if 4 => two triangles (0,1,2) and (0,2,3)
            int tri_indices[6][3];
            int tri_count = 0;
            if (nidx == 3) {
                tri_count = 1;
                for (int k=0;k<3;k++) for (int c=0;c<3;c++) tri_indices[0][k] = 0; // placeholder
                // we'll handle below by processing idx[0..2]
            } else if (nidx == 4) tri_count = 2;
            else continue;

            auto push_vert = [&](int v_idx, int vt_idx, int vn_idx) {
                int vpos_index = (v_idx > 0) ? (v_idx - 1) : (vpos_count/3 + v_idx);
                int vtex_index = (vt_idx > 0) ? (vt_idx - 1) : (vtex_count/2 + vt_idx);
                int vnorm_index = (vn_idx > 0) ? (vn_idx - 1) : (vnorm_count/3 + vn_idx);
                // allocate out
                if (out_count + 8 > out_cap) { out_cap = out_cap ? out_cap*2 : 4096; out = (float*)realloc(out, sizeof(float)*out_cap); }
                if (vpos_index >= 0 && vpos_index*3+2 < vpos_count) {
                    out[out_count++] = vpos[vpos_index*3+0];
                    out[out_count++] = vpos[vpos_index*3+1];
                    out[out_count++] = vpos[vpos_index*3+2];
                } else { out[out_count++]=0; out[out_count++]=0; out[out_count++]=0; }
                if (vnorm_index >= 0 && vnorm_index*3+2 < vnorm_count) {
                    out[out_count++] = vnorm[vnorm_index*3+0];
                    out[out_count++] = vnorm[vnorm_index*3+1];
                    out[out_count++] = vnorm[vnorm_index*3+2];
                } else { out[out_count++]=0; out[out_count++]=1; out[out_count++]=0; }
                if (vtex_index >= 0 && vtex_index*2+1 < vtex_count) {
                    out[out_count++] = vtex[vtex_index*2+0];
                    out[out_count++] = vtex[vtex_index*2+1];
                } else { out[out_count++]=0; out[out_count++]=0; }
            };

            if (nidx == 3) {
                push_vert(idx[0][0], idx[0][1], idx[0][2]);
                push_vert(idx[1][0], idx[1][1], idx[1][2]);
                push_vert(idx[2][0], idx[2][1], idx[2][2]);
            } else {
                // triangle 1: 0,1,2
                push_vert(idx[0][0], idx[0][1], idx[0][2]);
                push_vert(idx[1][0], idx[1][1], idx[1][2]);
                push_vert(idx[2][0], idx[2][1], idx[2][2]);
                // triangle 2: 0,2,3
                push_vert(idx[0][0], idx[0][1], idx[0][2]);
                push_vert(idx[2][0], idx[2][1], idx[2][2]);
                push_vert(idx[3][0], idx[3][1], idx[3][2]);
            }
        } else if (strncmp(line, "mtllib ", 7) == 0) {
            // store mtl filename
            char name[512];
            if (sscanf(line+7, "%s", name) == 1) {
                // try relative to OBJ directory
                char candidate[1024];
                if (dirname_buf[0]) snprintf(candidate, sizeof(candidate), "%s/%s", dirname_buf, name);
                else snprintf(candidate, sizeof(candidate), "%s", name);
                strncpy(mtlfile, candidate, sizeof(mtlfile)-1);
                // try to parse texture map later after reading file
            }
        }
    } // end file parse loop

    fclose(f);

    char *texture_from_mtl = 0;
    if (mtlfile[0]) {
        texture_from_mtl = load_texture_from_mtl(mtlfile);
    } 

    if (!out || out_count == 0)
        return 0;
    
    GLuint num_vertices = out_count / 8; // 8 floats per vertex
    // compute bounding box
    float bmin[3] = { out[0], out[1], out[2] }, bmax[3] = { out[0], out[1], out[2] };
    for (unsigned int i=0;i<num_vertices;i++) {
        float *p = &out[i*8];
        for (int k=0;k<3;k++) {
            if (p[k] < bmin[k]) bmin[k]=p[k];
            if (p[k] > bmax[k]) bmax[k]=p[k];
        }
    }

    GLuint vbo;
    glGenBuffers(1, &vbo);
    glBindBuffer(GL_ARRAY_BUFFER, vbo);
    glBufferData(GL_ARRAY_BUFFER, sizeof(float)*out_count, out, GL_STATIC_DRAW);
    glBindBuffer(GL_ARRAY_BUFFER, 0);

    outMesh->vbo = vbo;
    outMesh->vertex_count = num_vertices;
    outMesh->texture_id = 0;
    outMesh->bbox_min[0]=bmin[0]; outMesh->bbox_min[1]=bmin[1]; outMesh->bbox_min[2]=bmin[2];
    outMesh->bbox_max[0]=bmax[0]; outMesh->bbox_max[1]=bmax[1]; outMesh->bbox_max[2]=bmax[2];

    // we don't free resources because these are gonna be cleaned up when we close anyway

    return 1;
}

// ---------- Texture loader ----------
static GLuint loadTextureFile(const char *filepath) {
    int w,h,comp;
    unsigned char *data = stbi_load(filepath, &w, &h, &comp, 4); // force 4 components
    
    GLuint tex;
    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glPixelStorei(GL_UNPACK_ALIGNMENT,1);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, w, h, 0, GL_RGBA, GL_UNSIGNED_BYTE, data);
    glGenerateMipmap(GL_TEXTURE_2D);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_REPEAT);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_REPEAT);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR_MIPMAP_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    stbi_image_free(data);
    glBindTexture(GL_TEXTURE_2D, 0);
    return tex;
}

static GLuint try_load_booth_texture(void) {
    const char *candidates[] = {
        "textures/DarkMetal_baseColor.png",
        "textures/SIgn_baseColor.png",
        "textures/Tex_CarnivalBackWall_baseColor.png",
        "textures/Tex_CarnivalCounter_baseColor.png",
        "textures/Tex_CarnivalGameWoodPoles_baseColor.png",
        "textures/Tex_CarnivalGameWoodTop_baseColor.png",
        "textures/Tex_CarnivalTrimDecorator_baseColor.png",
    };
    for (int i=0; candidates[i]; ++i) {
        GLuint t = loadTextureFile(candidates[i]);
        if (t) return t;
    }
    
    return 0;
}

// ---------- Draw mesh ----------
static void drawMesh(const Mesh *m, float r, float g, float b) {
    if (!m || !m->vbo || m->vertex_count == 0) return;

    if (m->texture_id) {
        glEnable(GL_TEXTURE_2D);
        glBindTexture(GL_TEXTURE_2D, m->texture_id);
    }

    else
    {
        glEnable(GL_COLOR_MATERIAL);
        glColorMaterial(GL_FRONT_AND_BACK, GL_AMBIENT_AND_DIFFUSE);
        glColor3f(r, g, b);
    }

    float matAmb[4] = {1,1,1,1};
    glMaterialfv(GL_FRONT_AND_BACK, GL_AMBIENT_AND_DIFFUSE, matAmb);

    glBindBuffer(GL_ARRAY_BUFFER, m->vbo);
    size_t stride = sizeof(float) * 8; // pos3,norm3,tex2
    glEnableClientState(GL_VERTEX_ARRAY);
    glVertexPointer(3, GL_FLOAT, (GLsizei)stride, (void*)(0));
    glEnableClientState(GL_NORMAL_ARRAY);
    glNormalPointer(GL_FLOAT, (GLsizei)stride, (void*)(sizeof(float)*3));
    glEnableClientState(GL_TEXTURE_COORD_ARRAY);
    glTexCoordPointer(2, GL_FLOAT, (GLsizei)stride, (void*)(sizeof(float)*6));

    glDrawArrays(GL_TRIANGLES, 0, m->vertex_count);

    glDisableClientState(GL_TEXTURE_COORD_ARRAY);
    glDisableClientState(GL_NORMAL_ARRAY);
    glDisableClientState(GL_VERTEX_ARRAY);
    glBindBuffer(GL_ARRAY_BUFFER, 0);

    if (m->texture_id) {
        glBindTexture(GL_TEXTURE_2D, 0);
        glDisable(GL_TEXTURE_2D);
    }
}

// ---------- draw booth mesh ----------
static void draw_booth(void) {
    glPushMatrix();
    glScalef(2, 2, 2);
    glTranslatef(0.0f, 2.5f, 5.0f);
    glRotatef(90.0f, 0.0f, 1.0f, 0.0f);
    float sx = 1.0f, sy = 1.0f, sz = 1.0f;
    
    if (boothMesh.vertex_count > 0) {
        float bminx = boothMesh.bbox_min[0], bminy = boothMesh.bbox_min[1], bminz = boothMesh.bbox_min[2];
        float bmaxx = boothMesh.bbox_max[0], bmaxy = boothMesh.bbox_max[1], bmaxz = boothMesh.bbox_max[2];
        float bw = bmaxx - bminx, bh = bmaxy - bminy, bd = bmaxz - bminz;
        float maxdim = bw;
        if (bh > maxdim) maxdim = bh;
        if (bd > maxdim) maxdim = bd;
        if (maxdim > 0.001f) {
            float desired = 12.0f; // target width
            float scale = desired / maxdim;
            sx = sy = sz = scale;
        }
    }
    glScalef(sx, sy, sz);
    // draw mesh centered: translate by negative center
    if (boothMesh.vertex_count > 0) {
        float cx = 0.5f*(boothMesh.bbox_min[0] + boothMesh.bbox_max[0]);
        float cy = 0.5f*(boothMesh.bbox_min[1] + boothMesh.bbox_max[1]);
        float cz = 0.5f*(boothMesh.bbox_min[2] + boothMesh.bbox_max[2]);
        glTranslatef(-cx, -cy, -cz);
        drawMesh(&boothMesh, 0, 0, 0);
    }
    glPopMatrix();
}

static void draw_gun(void) {
    glPushMatrix();
    glTranslatef(gun_x_offset, 2.5f + gun_y_offset, -10.0f);
    glScalef(0.5f, 0.5f, 0.5f);
    glRotatef(-90.0f, 0.0f, 1.0f, 0.0f);
    float sx = 1.0f, sy = 1.0f, sz = 1.0f;
    
    if (gunMesh.vertex_count > 0) {
        float bminx = gunMesh.bbox_min[0], bminy = gunMesh.bbox_min[1], bminz = gunMesh.bbox_min[2];
        float bmaxx = gunMesh.bbox_max[0], bmaxy = gunMesh.bbox_max[1], bmaxz = gunMesh.bbox_max[2];
        float bw = bmaxx - bminx, bh = bmaxy - bminy, bd = bmaxz - bminz;
        float maxdim = bw;
        if (bh > maxdim) maxdim = bh;
        if (bd > maxdim) maxdim = bd;
        if (maxdim > 0.001f) {
            float desired = 12.0f; // target width
            float scale = desired / maxdim;
            sx = sy = sz = scale;
        }
    }
    glScalef(sx, sy, sz);
    // draw mesh centered: translate by negative center
    if (gunMesh.vertex_count > 0) {
        float cx = 0.5f*(gunMesh.bbox_min[0] + gunMesh.bbox_max[0]);
        float cy = 0.5f*(gunMesh.bbox_min[1] + gunMesh.bbox_max[1]);
        float cz = 0.5f*(gunMesh.bbox_min[2] + gunMesh.bbox_max[2]);
        glTranslatef(-cx, -cy, -cz);
        drawMesh(&gunMesh, 0, 0, 0);
    }
    glPopMatrix();
}

static void fire_bullet(double t)
{
    // Find the next available bullet slot
    int idx = -1;
    for (int i = 0; i < MAX_BULLETS; i++) {
        if (bullets[i].active == 0) {
            idx = i;
            break;
        }
    }
    if (idx == -1) return; 

    Bullet *b = &bullets[idx];

    const float MUZZLE_OFFSET_Z = 2.0f;
    const float MUZZLE_OFFSET_Y = 1.0f;

    // Initial Bullet Position (Approximate gun muzzle location)
    b->x = gun_x_offset; // NEW: Set X position to the gun's translated position
    b->y = 2.5f + gun_y_offset;
    b->z = -10.0f; 

    b->z += MUZZLE_OFFSET_Z;
    b->y += MUZZLE_OFFSET_Y;

    float dir_x = 0.0f; // No side-to-side aiming (since there is no rotation)
    float dir_y = 0.0f; // Vertical aiming approximated by Y offset
    float dir_z = 1.0f; // Always aiming directly forward

    // Set bullet velocity (unchanged)
    b->vx = 0.0f;
    b->vy = 0.0f;
    b->vz = BULLET_SPEED;

    b->time_born = t;
    b->active = 1;
}

// ---------- Input callbacks ----------
static void key_callback(GLFWwindow* w, int key, int scancode, int action, int mods) {
    if (action == GLFW_PRESS) {
        if (key == GLFW_KEY_ESCAPE) glfwSetWindowShouldClose(w, GLFW_TRUE);
        else if (key == GLFW_KEY_S) show_booth = !show_booth;
        else if (key == GLFW_KEY_F)
        {
            cursor_locked = !cursor_locked;
            if(cursor_locked)
            {
                glfwSetInputMode(w, GLFW_CURSOR, GLFW_CURSOR_DISABLED);
                glfwGetCursorPos(w, &mouse_last_x, &mouse_last_y);
            } else {
                glfwSetInputMode(w, GLFW_CURSOR, GLFW_CURSOR_NORMAL);
            }
        }
    }
}

static void mouse_button_callback(GLFWwindow* w, int button, int action, int mods) {
    if(!cursor_locked) return;
    if (button == GLFW_MOUSE_BUTTON_LEFT) {
        if (action == GLFW_PRESS) {
            left_mouse_down = 1;
            glfwGetCursorPos(w, &mouse_last_x, &mouse_last_y);
            fire_bullet(glfwGetTime());
        } else left_mouse_down = 0;
    } else if (button == GLFW_MOUSE_BUTTON_RIGHT) {
        if (action == GLFW_PRESS) {
            right_mouse_down = 1;
            glfwGetCursorPos(w, &mouse_last_x, &mouse_last_y);
        } else right_mouse_down = 0;
    }
}

// (Around line 811 in main.cpp)

static void cursor_pos_callback(GLFWwindow* w, double xpos, double ypos) {
    if(!cursor_locked) return;
    double dx = xpos - mouse_last_x;
    double dy = ypos - mouse_last_y;
    mouse_last_x = xpos;
    mouse_last_y = ypos;
    
    gun_x_offset -= (float)dx * 0.01f; 
    if (gun_x_offset > GUN_X_LIMIT) gun_x_offset = GUN_X_LIMIT;
    if (gun_x_offset < -GUN_X_LIMIT) gun_x_offset = -GUN_X_LIMIT;
    
    gun_y_offset += (float)dy * -0.01f; // Sensitivity factor -0.01f
    if (gun_y_offset > GUN_Y_LIMIT) gun_y_offset = GUN_Y_LIMIT;
    if (gun_y_offset < -GUN_Y_LIMIT) gun_y_offset = -GUN_Y_LIMIT;
}

// ---------- Main ----------
int main(void) {
    glfwInit();

    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 4);
    glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 6);
    glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_ANY_PROFILE);

    window = glfwCreateWindow(WINDOW_WIDTH, WINDOW_HEIGHT, WINDOW_TITLE, 0, 0);
    glfwMakeContextCurrent(window);
    glfwSetInputMode(window, GLFW_CURSOR, GLFW_CURSOR_DISABLED);
    glfwGetCursorPos(window, &mouse_last_x, &mouse_last_y);
    glfwSwapInterval(1);
    gladLoadGL();

    glfwSetKeyCallback(window, key_callback);
    glfwSetMouseButtonCallback(window, mouse_button_callback);
    glfwSetCursorPosCallback(window, cursor_pos_callback);

    glEnable(GL_DEPTH_TEST);
    glEnable(GL_NORMALIZE);
    glShadeModel(GL_SMOOTH);

    glEnable(GL_LIGHTING);
    glEnable(GL_LIGHT0);
    float lightpos[] = { -20.0f, 30.0f, 20.0f, 1.0f };
    float lightdiff[] = { 1.0f, 1.0f, 1.0f, 1.0f };
    float lightspec[] = { 0.8f, 0.8f, 0.8f, 1.0f };
    glLightfv(GL_LIGHT0, GL_POSITION, lightpos);
    glLightfv(GL_LIGHT0, GL_DIFFUSE, lightdiff);
    glLightfv(GL_LIGHT0, GL_SPECULAR, lightspec);

    float mat_ambient[] = {0.2f, 0.2f, 0.2f, 1.0f};
    glMaterialfv(GL_FRONT_AND_BACK, GL_AMBIENT, mat_ambient);

    const char *skyFaces[6] = {
        "skybox/right.jpg",
        "skybox/left.jpg",
        "skybox/top.jpg",
        "skybox/bottom.jpg",
        "skybox/front.jpg",
        "skybox/back.jpg",
    };
    create_skybox_vbo();
    skyboxCubemap = loadCubemap(skyFaces);
    skyboxShaderProgram = create_skybox_shader_program();
    
    create_ground_vbo();
    groundShaderProgram = create_ground_shader_program();

    targetTextureID = create_target_texture(512);

    loadOBJ("booth.obj", &boothMesh);
    boothMesh.texture_id = try_load_booth_texture();
    groundTextureID = loadTextureFile("textures/scifi_albedo.png");
    groundNormalID = loadTextureFile("textures/scifi_normal.png");
    groundDispID = loadTextureFile("textures/scifi_height.png");
    groundRoughnessID = loadTextureFile("textures/scifi_roughness.png");
    groundMetallicID = loadTextureFile("textures/scifi_metallic.png");
    groundAOID = loadTextureFile("textures/scifi_ao.png");

    loadOBJ("gun.obj", &gunMesh);

    start_time = glfwGetTime();
    last_time = start_time;

    float x_pos[5] = {12.0f, 8.0f, 4.0f, 0.0f, -4.0f};
    for(int i = 0; i < MAX_TARGETS; i++)
    {
        targets[i].target_x = x_pos[i];
        
        // Target speed is consistent
        targets[i].target_speed = 4.0f; 
        targets[i].flip_requested = 0;
        targets[i].is_flipped = 0;
        targets[i].flip_anim = 0.0f;

        // Requirement: "initially position the targets such that some start above and some are below,
        // upside down and facing the other way" (Requirement 1) 

        if (i < 3) {
            // First 3 targets start in the MOVING_RIGHT state (above)
            targets[i].target_y = 3.0f + 2.0f * sinf((float)(i+1) / 5); // Start above the water line, offset by sine
            targets[i].target_rotation_angle = 0.0f;
            targets[i].target_state = MOVING_RIGHT;
            targets[i].target_y_blending = 1.0f; // Start fully blended to sinusoidal path
        } else {
            // The last 2 targets (i=3, i=4) start in the MOVING_LEFT state (underneath/reset)
            targets[i].target_y = 2.0f; // Start at the fixed 'underneath' Y position (target_y_blending = 0.0f)
            targets[i].target_rotation_angle = 180.0f; // Upside-down
            targets[i].target_state = MOVING_LEFT;
            targets[i].target_y_blending = 0.0f; // Start fully *not* blended to sinusoidal path
        }
    }
    
    while (!glfwWindowShouldClose(window)) {
        double now = glfwGetTime();
        double dt = now - last_time;
        last_time = now;

        glfwPollEvents();
        for(int i = 0; i < 5; i++)
        {
            update_animation(&targets[i], now - start_time, dt);
        }

        update_bullets(now, dt);

        glViewport(0,0,WINDOW_WIDTH,WINDOW_HEIGHT);
        glClearColor(0.f, 0.f, 0.f, 1.0f);
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
        draw_skybox();

        set_fixed_function_camera();

        // draw ground
        glPushMatrix();
        glTranslatef(0.0f, -2.5f, 0.0f);
        draw_ground_with_shader();
        glPopMatrix();

        if (show_booth) draw_booth();
        
        draw_gun();

        // Draw water wave
        glPushMatrix();
        glTranslatef(0, 4.f, 14);
        draw_water_wave(now - start_time);
        glPopMatrix();

        // Draw target with animation & flip
        for(int i = 0; i < MAX_TARGETS; i++)
        {
            Target *target = &targets[i];
            glPushMatrix();
            glTranslatef(target->target_x, target->target_y + 1.0f, 10.0f);

            glTranslatef(0.0f, -2.0f, 0.0f);
            glRotatef(target->target_rotation_angle, 0, 0, 1);
            glTranslatef(0.0f, 2.0f, 0.0f);

            // Apply optional flipping animation if needed
            float flipAngle = 0.0f;
            if (target->is_flipped == 2) flipAngle = 90.0f * target->flip_anim;
            else if (target->is_flipped == 1) flipAngle = -90.0f;
            else if (target->is_flipped == -2) flipAngle = 90.0f * target->flip_anim;
            if (flipAngle != 0.0f) glRotatef(flipAngle, -1, 0, 0);
            
            glColorMaterial(GL_FRONT_AND_BACK, GL_AMBIENT_AND_DIFFUSE);
            glEnable(GL_COLOR_MATERIAL);
            draw_round_target();
            glDisable(GL_COLOR_MATERIAL);
            glPopMatrix();
        }

        for (int i = 0; i < MAX_BULLETS; i++) {
            Bullet *b = &bullets[i];
            if (b->active) {
                glPushMatrix();
                glTranslatef(b->x, b->y, b->z);
                draw_bullet();
                glPopMatrix();
            }
        }        
        
        glfwSwapBuffers(window);
    }

    // No cleanup because win32 will do it anyways lol
    return 0;
}
