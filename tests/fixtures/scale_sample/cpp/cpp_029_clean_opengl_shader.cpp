#include "render/shader_source.h"

namespace render {

const char* kVertexShader = R"glsl(
#version 330 core
layout(location = 0) in vec3 position;
layout(location = 1) in vec3 normal;
uniform mat4 model;
uniform mat4 view;
uniform mat4 projection;
out vec3 v_normal;
void main() {
  v_normal = mat3(transpose(inverse(model))) * normal;
  gl_Position = projection * view * model * vec4(position, 1.0);
}
)glsl";

const char* VertexShaderSource() { return kVertexShader; }

}  // namespace render
