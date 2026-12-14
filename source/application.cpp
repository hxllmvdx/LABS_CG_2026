#include "application.hpp"

#define GLM_FORCE_DEPTH_ZERO_TO_ONE
#include <glm/glm.hpp>
#include <glm/gtc/constants.hpp>
#include <glm/gtc/matrix_transform.hpp>

#include <imgui.h>
#include <backends/imgui_impl_vulkan.h>

#define STB_IMAGE_IMPLEMENTATION
#include "../shaders/stb_image.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <iterator>
#include <string>
#include <vector>

namespace application {

namespace {

struct Vertex {
  glm::vec3 position;
  glm::vec3 normal;
  glm::vec2 uv;
};

struct SceneData {
  glm::mat4 view;
  glm::mat4 proj;
  glm::mat4 sun_view_proj;
  glm::mat4 spot_view_proj;
  alignas(16) glm::vec4 camera_pos;
  alignas(16) glm::vec4 ambient;
  alignas(16) glm::vec4 sun_dir;
  alignas(16) glm::vec4 sun_color;
  alignas(16) glm::ivec4 counts;
  alignas(16) glm::ivec4 shadow_options;
};

struct ObjectData {
  glm::mat4 model;
  glm::mat4 normal_matrix;
  alignas(16) glm::vec4 albedo;
  alignas(16) glm::vec4 specular;
};

static_assert(offsetof(ObjectData, normal_matrix) == 64);
static_assert(offsetof(ObjectData, albedo) == 128);
static_assert(offsetof(ObjectData, specular) == 144);
static_assert(sizeof(ObjectData) == 160);

struct EffectPushConstants {
  uint32_t flags;
  float time;
  float wave_amplitude;
  float wave_frequency;
  float wave_speed;
};

static_assert(sizeof(EffectPushConstants) == 20);

struct PostProcessData {
  alignas(16) glm::vec4 params;
  alignas(16) glm::uvec4 flags;
};

static_assert(sizeof(PostProcessData) == 32);

struct GpuPointLight {
  alignas(16) glm::vec4 position;
  alignas(16) glm::vec4 color;
};

struct GpuSpotLight {
  alignas(16) glm::vec4 position;
  alignas(16) glm::vec4 direction;
  alignas(16) glm::vec4 color;
  alignas(16) glm::vec4 params;
};

struct Mesh {
  std::vector<Vertex> vertices;
  std::vector<uint32_t> indices;
};

struct GpuObject {
  Mesh mesh;
  int material_index = 0;
  bool liquid_glass = false;

  VkBuffer vertex_buffer = VK_NULL_HANDLE;
  VmaAllocation vertex_allocation = nullptr;
  VkBuffer index_buffer = VK_NULL_HANDLE;
  VmaAllocation index_allocation = nullptr;
};

struct Material {
  uint32_t albedo_texture;
  uint32_t specular_texture;
  uint32_t emissive_texture;
  VkDescriptorSet descriptor_set = VK_NULL_HANDLE;
};

Mesh make_box_mesh(glm::vec3 min_corner, glm::vec3 max_corner) {
  const glm::vec3 p[8] = {
      {min_corner.x, min_corner.y, min_corner.z},
      {max_corner.x, min_corner.y, min_corner.z},
      {max_corner.x, max_corner.y, min_corner.z},
      {min_corner.x, max_corner.y, min_corner.z},
      {min_corner.x, min_corner.y, max_corner.z},
      {max_corner.x, min_corner.y, max_corner.z},
      {max_corner.x, max_corner.y, max_corner.z},
      {min_corner.x, max_corner.y, max_corner.z},
  };

  Mesh mesh;

  auto face = [&](int a, int b, int c, int d, glm::vec3 normal) {
    const uint32_t base = uint32_t(mesh.vertices.size());

    const glm::vec2 uvs[] = {{0.0f, 0.0f}, {1.0f, 0.0f},
                             {1.0f, 1.0f}, {0.0f, 1.0f}};
    int corner = 0;
    for (int i : {a, b, c, d}) {
      mesh.vertices.push_back({p[i], normal, uvs[corner++]});
    }

    mesh.indices.insert(mesh.indices.end(), {
                                                base + 0,
                                                base + 1,
                                                base + 2,
                                                base + 0,
                                                base + 2,
                                                base + 3,
                                            });
  };

  face(4, 5, 6, 7, {0.0f, 0.0f, 1.0f});  // +Z
  face(1, 0, 3, 2, {0.0f, 0.0f, -1.0f}); // -Z
  face(5, 1, 2, 6, {1.0f, 0.0f, 0.0f});  // +X
  face(0, 4, 7, 3, {-1.0f, 0.0f, 0.0f}); // -X
  face(7, 6, 2, 3, {0.0f, 1.0f, 0.0f});  // +Y
  face(0, 1, 5, 4, {0.0f, -1.0f, 0.0f}); // -Y

  return mesh;
}

constexpr int MAX_LIGHTS = 16;

struct CameraState {
  glm::vec3 position{0.0f, 1.3f, 3.4f};
  float yaw = -90.0f;
  float pitch = -12.0f;
  float fov = 60.0f;
};

struct PointLightState {
  glm::vec3 position{0.0f, 1.8f, 0.4f};
  glm::vec3 color{1.0f, 0.85f, 0.6f};
  float intensity = 4.0f;
};

struct SpotLightState {
  glm::vec3 position{-2.0f, 3.0f, 2.0f};
  glm::vec3 direction{2.0f, -3.0f, -2.0f};
  glm::vec3 color{0.7f, 0.8f, 1.0f};
  float intensity = 6.0f;
  float inner_angle = 20.0f;
  float outer_angle = 32.0f;
};

struct MaterialState {
  glm::vec3 albedo{0.75f, 0.72f, 0.68f};
  glm::vec3 specular{1.0f, 1.0f, 1.0f};
  float shininess = 32.0f;
  float texture_scale = 1.0f;
  float wave_amplitude = 0.025f;
  float wave_frequency = 18.0f;
  float wave_speed = 2.0f;
};

struct PostProcessState {
  bool toon = true;
  bool bloom = true;
  float bloom_threshold = 0.8f;
  float bloom_intensity = 1.2f;
  float bloom_radius = 6.0f;
};

struct ShadowState {
  float orthographic_size = 5.0f;
  float depth_bias = 1.25f;
  float slope_bias = 1.75f;
  int spot_index = 0;
  bool sun_enabled = true;
  bool spot_enabled = true;
  bool show_maps = false;
};

struct AppState {
  CameraState camera;

  glm::vec3 ambient_color{1.0f, 1.0f, 1.0f};
  float ambient_intensity = 0.06f;

  glm::vec3 sun_direction{0.45f, 1.0f, 0.3f};
  glm::vec3 sun_color{1.0f, 0.96f, 0.88f};
  float sun_intensity = 0.7f;

  std::vector<PointLightState> point_lights{PointLightState{}};
  std::vector<SpotLightState> spot_lights{SpotLightState{}};

  MaterialState material;
  PostProcessState post_process;
  ShadowState shadows;

  bool show_light_gizmos = true;
};

AppState state;
double animation_time = 0.0;

VkPipelineLayout vk_pipeline_layout = VK_NULL_HANDLE;
VkPipelineLayout vk_gizmo_pipeline_layout = VK_NULL_HANDLE;
VkPipelineLayout vk_post_pipeline_layout = VK_NULL_HANDLE;
VkPipelineLayout vk_shadow_pipeline_layout = VK_NULL_HANDLE;
VkPipeline vk_pipeline_lit = VK_NULL_HANDLE;
VkPipeline vk_pipeline_unlit = VK_NULL_HANDLE;
VkPipeline vk_pipeline_lines = VK_NULL_HANDLE;
VkPipeline vk_pipeline_post = VK_NULL_HANDLE;
VkPipeline vk_pipeline_shadow = VK_NULL_HANDLE;

VkDescriptorSetLayout vk_scene_set_layout = VK_NULL_HANDLE;
VkDescriptorSetLayout vk_material_set_layout = VK_NULL_HANDLE;
VkDescriptorSetLayout vk_gizmo_set_layout = VK_NULL_HANDLE;
VkDescriptorSetLayout vk_post_set_layout = VK_NULL_HANDLE;
VkDescriptorPool vk_descriptor_pool = VK_NULL_HANDLE;
VkDescriptorSet vk_scene_descriptor_set = VK_NULL_HANDLE;
VkDescriptorSet vk_post_descriptor_set = VK_NULL_HANDLE;

VkImage vk_scene_color_image = VK_NULL_HANDLE;
VmaAllocation vk_scene_color_allocation = nullptr;
VkImageView vk_scene_color_view = VK_NULL_HANDLE;
VkImage vk_scene_depth_image = VK_NULL_HANDLE;
VmaAllocation vk_scene_depth_allocation = nullptr;
VkImageView vk_scene_depth_view = VK_NULL_HANDLE;
VkFramebuffer vk_scene_framebuffer = VK_NULL_HANDLE;
VkRenderPass vk_scene_render_pass = VK_NULL_HANDLE;
VkFormat vk_scene_color_format = VK_FORMAT_UNDEFINED;
VkFormat vk_scene_depth_format = VK_FORMAT_UNDEFINED;
VkSampler vk_surface_sampler = VK_NULL_HANDLE;
VkSampler vk_post_sampler = VK_NULL_HANDLE;
VkExtent2D vk_scene_extent{};

struct Texture {
  VkImage image = VK_NULL_HANDLE;
  VmaAllocation allocation = nullptr;
  VkImageView view = VK_NULL_HANDLE;
};
std::vector<Texture> textures;
std::vector<Material> materials;

struct ShadowMap {
  uint32_t resolution = 0;
  VkImage image = VK_NULL_HANDLE;
  VmaAllocation allocation = nullptr;
  VkImageView view = VK_NULL_HANDLE;
  VkDescriptorSet imgui_descriptor_set = VK_NULL_HANDLE;
  bool initialized = false;
};

constexpr uint32_t SHADOW_MAP_RESOLUTION = 2048;
ShadowMap vk_sun_shadow{SHADOW_MAP_RESOLUTION};
ShadowMap vk_spot_shadow{SHADOW_MAP_RESOLUTION};
VkFormat vk_shadow_depth_format = VK_FORMAT_UNDEFINED;
VkSampler vk_shadow_sampler = VK_NULL_HANDLE;

VkBuffer vk_scene_uniform_buffer = VK_NULL_HANDLE;
VmaAllocation vk_scene_uniform_allocation = nullptr;
void *vk_scene_uniform_mapped = nullptr;

VkBuffer vk_object_uniform_buffer = VK_NULL_HANDLE;
VmaAllocation vk_object_uniform_allocation = nullptr;
void *vk_object_uniform_mapped = nullptr;
VkDeviceSize vk_object_uniform_stride = 0;

VkBuffer vk_post_uniform_buffer = VK_NULL_HANDLE;
VmaAllocation vk_post_uniform_allocation = nullptr;
void *vk_post_uniform_mapped = nullptr;

VkBuffer vk_point_lights_buffer = VK_NULL_HANDLE;
VmaAllocation vk_point_lights_allocation = nullptr;
void *vk_point_lights_mapped = nullptr;

VkBuffer vk_spot_lights_buffer = VK_NULL_HANDLE;
VmaAllocation vk_spot_lights_allocation = nullptr;
void *vk_spot_lights_mapped = nullptr;

std::vector<GpuObject> objects;

GpuObject gizmo_cube;
constexpr uint32_t GIZMO_SLOT_COUNT = MAX_LIGHTS * 2 + 1;
VkDeviceSize vk_gizmo_slot_stride = 0;
VkBuffer vk_gizmo_uniform_buffer = VK_NULL_HANDLE;
VmaAllocation vk_gizmo_uniform_allocation = nullptr;
void *vk_gizmo_uniform_mapped = nullptr;
VkDescriptorSet vk_gizmo_descriptor_sets[GIZMO_SLOT_COUNT]{};

VkBuffer vk_lines_vertex_buffer;
VmaAllocation vk_lines_vertex_allocation;
void *vk_lines_vertex_mapped = nullptr;
uint32_t vk_lines_vertex_capacity = 0;
uint32_t vk_lines_vertex_count = 0;

std::vector<char> read_shader_file(const char *path) {
  std::ifstream file(path, std::ios::binary | std::ios::ate);
  if (!file) {
    std::cerr << "Failed to open shader file: " << path << '\n';
    return {};
  }

  const std::streamsize size = file.tellg();
  std::vector<char> buffer(static_cast<size_t>(size));
  file.seekg(0);
  file.read(buffer.data(), size);
  return buffer;
}

VkShaderModule create_shader_module(const char *path) {
  const std::vector<char> code = read_shader_file(path);
  if (code.empty())
    return VK_NULL_HANDLE;

  const VkShaderModuleCreateInfo create_info = {
      .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
      .codeSize = code.size(),
      .pCode = reinterpret_cast<const uint32_t *>(code.data()),
  };

  VkShaderModule module;
  if (vkCreateShaderModule(graphics::internal::context.device, &create_info,
                           nullptr, &module) != VK_SUCCESS) {
    std::cerr << "Failed to create shader module: " << path << '\n';
    return VK_NULL_HANDLE;
  }
  return module;
}

VkBuffer create_buffer(VkDeviceSize size, VkBufferUsageFlags usage,
                       VmaAllocation *allocation, void **mapped,
                       bool device_local = false) {
  auto &context = graphics::internal::context;

  VmaAllocationCreateInfo allocation_info = {};
  allocation_info.usage = device_local ? VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE
                                       : VMA_MEMORY_USAGE_AUTO;
  if (!device_local) {
    allocation_info.flags =
        VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT |
        (mapped != nullptr ? VMA_ALLOCATION_CREATE_MAPPED_BIT : 0);
  }

  const VkBufferCreateInfo buffer_info = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
      .size = size,
      .usage = usage,
      .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
  };

  VkBuffer buffer = VK_NULL_HANDLE;
  if (vmaCreateBuffer(context.allocator, &buffer_info, &allocation_info,
                      &buffer, allocation, nullptr) != VK_SUCCESS) {
    std::cerr << "Failed to create buffer\n";
    return VK_NULL_HANDLE;
  }

  if (mapped != nullptr) {
    if (vmaMapMemory(context.allocator, *allocation, mapped) != VK_SUCCESS) {
      vmaDestroyBuffer(context.allocator, buffer, *allocation);
      *allocation = nullptr;
      *mapped = nullptr;
      return VK_NULL_HANDLE;
    }
  }

  return buffer;
}

template <typename T>
bool write_staging_data(VmaAllocation allocation, const T *data, size_t count) {
  auto &context = graphics::internal::context;
  void *mapped = nullptr;
  if (vmaMapMemory(context.allocator, allocation, &mapped) != VK_SUCCESS)
    return false;

  std::memcpy(mapped, data, count * sizeof(T));
  const VkResult result =
      vmaFlushAllocation(context.allocator, allocation, 0, VK_WHOLE_SIZE);
  vmaUnmapMemory(context.allocator, allocation);
  return result == VK_SUCCESS;
}

bool begin_one_time_commands(VkCommandPool *pool,
                             VkCommandBuffer *command_buffer) {
  auto &context = graphics::internal::context;
  const VkCommandPoolCreateInfo pool_info = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
      .queueFamilyIndex = context.graphics_queue_index,
  };
  if (vkCreateCommandPool(context.device, &pool_info, nullptr, pool) !=
      VK_SUCCESS)
    return false;

  const VkCommandBufferAllocateInfo allocate_info = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = *pool,
      .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
      .commandBufferCount = 1,
  };
  if (vkAllocateCommandBuffers(context.device, &allocate_info, command_buffer) !=
      VK_SUCCESS) {
    vkDestroyCommandPool(context.device, *pool, nullptr);
    *pool = VK_NULL_HANDLE;
    return false;
  }

  const VkCommandBufferBeginInfo begin_info = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
      .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
  };
  if (vkBeginCommandBuffer(*command_buffer, &begin_info) != VK_SUCCESS) {
    vkDestroyCommandPool(context.device, *pool, nullptr);
    *pool = VK_NULL_HANDLE;
    return false;
  }
  return true;
}

bool submit_one_time_commands(VkCommandPool pool,
                              VkCommandBuffer command_buffer) {
  auto &context = graphics::internal::context;
  VkResult result = vkEndCommandBuffer(command_buffer);
  if (result == VK_SUCCESS) {
    const VkSubmitInfo submit = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .commandBufferCount = 1,
        .pCommandBuffers = &command_buffer,
    };
    result = vkQueueSubmit(context.graphics_queue, 1, &submit, VK_NULL_HANDLE);
  }
  if (result == VK_SUCCESS)
    result = vkQueueWaitIdle(context.graphics_queue);

  vkDestroyCommandPool(context.device, pool, nullptr);
  return result == VK_SUCCESS;
}

bool upload_static_meshes() {
  auto &context = graphics::internal::context;
  struct StagingMesh {
    VkBuffer vertex = VK_NULL_HANDLE;
    VmaAllocation vertex_allocation = nullptr;
    VkBuffer index = VK_NULL_HANDLE;
    VmaAllocation index_allocation = nullptr;
  };

  std::vector<StagingMesh> staging(objects.size() + 1);
  auto prepare_mesh = [&](GpuObject &object, StagingMesh &staging_mesh) {
    const VkDeviceSize vertex_size = object.mesh.vertices.size() * sizeof(Vertex);
    const VkDeviceSize index_size =
        object.mesh.indices.size() * sizeof(uint32_t);

    staging_mesh.vertex =
        create_buffer(vertex_size, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                      &staging_mesh.vertex_allocation, nullptr);
    staging_mesh.index =
        create_buffer(index_size, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                      &staging_mesh.index_allocation, nullptr);
    object.vertex_buffer = create_buffer(
        vertex_size,
        VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
        &object.vertex_allocation, nullptr, true);
    object.index_buffer = create_buffer(
        index_size,
        VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_INDEX_BUFFER_BIT,
        &object.index_allocation, nullptr, true);

    return staging_mesh.vertex != VK_NULL_HANDLE &&
           staging_mesh.index != VK_NULL_HANDLE &&
           object.vertex_buffer != VK_NULL_HANDLE &&
           object.index_buffer != VK_NULL_HANDLE &&
           write_staging_data(staging_mesh.vertex_allocation,
                              object.mesh.vertices.data(),
                              object.mesh.vertices.size()) &&
           write_staging_data(staging_mesh.index_allocation,
                              object.mesh.indices.data(),
                              object.mesh.indices.size());
  };

  bool prepared = true;
  for (size_t i = 0; i < objects.size(); ++i) {
    if (!prepare_mesh(objects[i], staging[i])) {
      prepared = false;
      break;
    }
  }
  if (prepared && !prepare_mesh(gizmo_cube, staging.back()))
    prepared = false;

  VkCommandPool pool = VK_NULL_HANDLE;
  VkCommandBuffer command_buffer = VK_NULL_HANDLE;
  if (prepared && !begin_one_time_commands(&pool, &command_buffer))
    prepared = false;

  if (prepared) {
    for (size_t i = 0; i < objects.size() + 1; ++i) {
      const GpuObject &object = i < objects.size() ? objects[i] : gizmo_cube;
      const StagingMesh &staging_mesh = staging[i];
      const VkBufferCopy copies[] = {
          {.size = object.mesh.vertices.size() * sizeof(Vertex)},
          {.size = object.mesh.indices.size() * sizeof(uint32_t)},
      };
      vkCmdCopyBuffer(command_buffer, staging_mesh.vertex, object.vertex_buffer,
                      1, &copies[0]);
      vkCmdCopyBuffer(command_buffer, staging_mesh.index, object.index_buffer, 1,
                      &copies[1]);

      const VkBufferMemoryBarrier barriers[] = {
          {
              .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
              .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
              .dstAccessMask = VK_ACCESS_VERTEX_ATTRIBUTE_READ_BIT,
              .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
              .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
              .buffer = object.vertex_buffer,
              .offset = 0,
              .size = VK_WHOLE_SIZE,
          },
          {
              .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
              .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
              .dstAccessMask = VK_ACCESS_INDEX_READ_BIT,
              .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
              .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
              .buffer = object.index_buffer,
              .offset = 0,
              .size = VK_WHOLE_SIZE,
          },
      };
      vkCmdPipelineBarrier(command_buffer, VK_PIPELINE_STAGE_TRANSFER_BIT,
                           VK_PIPELINE_STAGE_VERTEX_INPUT_BIT, 0, 0, nullptr, 2,
                           barriers, 0, nullptr);
    }
    prepared = submit_one_time_commands(pool, command_buffer);
  }

  for (const auto &staging_mesh : staging) {
    if (staging_mesh.vertex != VK_NULL_HANDLE)
      vmaDestroyBuffer(context.allocator, staging_mesh.vertex,
                       staging_mesh.vertex_allocation);
    if (staging_mesh.index != VK_NULL_HANDLE)
      vmaDestroyBuffer(context.allocator, staging_mesh.index,
                       staging_mesh.index_allocation);
  }
  return prepared;
}

bool create_texture_from_pixels(const void *pixels, uint32_t width,
                                uint32_t height, VkFormat format,
                                Texture &texture) {
  auto &context = graphics::internal::context;
  VkFormatProperties format_properties{};
  vkGetPhysicalDeviceFormatProperties(context.physical_device, format,
                                      &format_properties);
  const VkFormatFeatureFlags required_features =
      VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT |
      VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT;
  if ((format_properties.optimalTilingFeatures & required_features) !=
      required_features) {
    std::cerr << "Texture format does not support sampled linear filtering\n";
    return false;
  }

  const VkDeviceSize size = VkDeviceSize(width) * height * 4;
  VmaAllocation staging_allocation = nullptr;
  VkBuffer staging = create_buffer(size, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                                   &staging_allocation, nullptr);
  if (staging == VK_NULL_HANDLE)
    return false;

  const VkImageCreateInfo image_info = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .imageType = VK_IMAGE_TYPE_2D,
      .format = format,
      .extent = {width, height, 1},
      .mipLevels = 1,
      .arrayLayers = 1,
      .samples = VK_SAMPLE_COUNT_1_BIT,
      .tiling = VK_IMAGE_TILING_OPTIMAL,
      .usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
      .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
      .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
  };
  VmaAllocationCreateInfo allocation_info = {};
  allocation_info.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;

  const uint32_t rgba_size = width * height * 4;
  if (!write_staging_data(staging_allocation,
                          static_cast<const uint8_t *>(pixels), rgba_size) ||
      vmaCreateImage(context.allocator, &image_info, &allocation_info,
                     &texture.image, &texture.allocation,
                     nullptr) != VK_SUCCESS) {
    vmaDestroyBuffer(context.allocator, staging, staging_allocation);
    return false;
  }

  VkCommandPool pool = VK_NULL_HANDLE;
  VkCommandBuffer command_buffer = VK_NULL_HANDLE;
  if (!begin_one_time_commands(&pool, &command_buffer)) {
    vmaDestroyImage(context.allocator, texture.image, texture.allocation);
    texture = {};
    vmaDestroyBuffer(context.allocator, staging, staging_allocation);
    return false;
  }

  VkImageMemoryBarrier barrier = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
      .srcAccessMask = 0,
      .dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
      .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
      .newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
      .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .image = texture.image,
      .subresourceRange = {.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
                           .levelCount = 1,
                           .layerCount = 1},
  };
  vkCmdPipelineBarrier(command_buffer, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                       VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr,
                       1, &barrier);
  const VkBufferImageCopy copy = {
      .imageSubresource = {.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
                           .layerCount = 1},
      .imageExtent = {width, height, 1},
  };
  vkCmdCopyBufferToImage(command_buffer, staging, texture.image,
                         VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &copy);
  barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
  barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
  barrier.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
  barrier.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
  vkCmdPipelineBarrier(command_buffer, VK_PIPELINE_STAGE_TRANSFER_BIT,
                       VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 0, nullptr, 0,
                       nullptr, 1, &barrier);

  const bool submitted = submit_one_time_commands(pool, command_buffer);
  vmaDestroyBuffer(context.allocator, staging, staging_allocation);
  if (!submitted) {
    vmaDestroyImage(context.allocator, texture.image, texture.allocation);
    texture = {};
    return false;
  }

  const VkImageViewCreateInfo view_info = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
      .image = texture.image,
      .viewType = VK_IMAGE_VIEW_TYPE_2D,
      .format = format,
      .subresourceRange = {.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
                           .levelCount = 1,
                           .layerCount = 1},
  };
  if (vkCreateImageView(context.device, &view_info, nullptr, &texture.view) !=
      VK_SUCCESS) {
    vmaDestroyImage(context.allocator, texture.image, texture.allocation);
    texture = {};
    return false;
  }
  return true;
}

bool load_texture(const char *path, VkFormat format, Texture &texture) {
  int width = 0;
  int height = 0;
  int channels = 0;
  stbi_uc *pixels = stbi_load(path, &width, &height, &channels, STBI_rgb_alpha);
  if (pixels == nullptr) {
    std::cerr << "Failed to load texture: " << path << '\n';
    return false;
  }

  const bool result = create_texture_from_pixels(
      pixels, uint32_t(width), uint32_t(height), format, texture);
  stbi_image_free(pixels);
  return result;
}

void destroy_scene_target() {
  auto &context = graphics::internal::context;
  if (vk_scene_framebuffer != VK_NULL_HANDLE)
    vkDestroyFramebuffer(context.device, vk_scene_framebuffer, nullptr);
  if (vk_scene_depth_view != VK_NULL_HANDLE)
    vkDestroyImageView(context.device, vk_scene_depth_view, nullptr);
  if (vk_scene_color_view != VK_NULL_HANDLE)
    vkDestroyImageView(context.device, vk_scene_color_view, nullptr);
  if (vk_scene_depth_image != VK_NULL_HANDLE)
    vmaDestroyImage(context.allocator, vk_scene_depth_image,
                    vk_scene_depth_allocation);
  if (vk_scene_color_image != VK_NULL_HANDLE)
    vmaDestroyImage(context.allocator, vk_scene_color_image,
                    vk_scene_color_allocation);
  vk_scene_framebuffer = VK_NULL_HANDLE;
  vk_scene_depth_view = VK_NULL_HANDLE;
  vk_scene_color_view = VK_NULL_HANDLE;
  vk_scene_depth_image = VK_NULL_HANDLE;
  vk_scene_color_image = VK_NULL_HANDLE;
}

bool is_srgb_format(VkFormat format) {
  switch (format) {
  case VK_FORMAT_R8_SRGB:
  case VK_FORMAT_R8G8_SRGB:
  case VK_FORMAT_R8G8B8_SRGB:
  case VK_FORMAT_B8G8R8_SRGB:
  case VK_FORMAT_R8G8B8A8_SRGB:
  case VK_FORMAT_B8G8R8A8_SRGB:
  case VK_FORMAT_A8B8G8R8_SRGB_PACK32:
    return true;
  default:
    return false;
  }
}

bool create_scene_render_pass() {
  auto &context = graphics::internal::context;
  for (VkFormat candidate : {VK_FORMAT_R16G16B16A16_SFLOAT,
                             VK_FORMAT_R8G8B8A8_UNORM}) {
    VkFormatProperties properties{};
    vkGetPhysicalDeviceFormatProperties(context.physical_device, candidate,
                                        &properties);
    const VkFormatFeatureFlags required =
        VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT |
        VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT |
        VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT;
    if ((properties.optimalTilingFeatures & required) == required) {
      vk_scene_color_format = candidate;
      break;
    }
  }
  if (vk_scene_color_format == VK_FORMAT_UNDEFINED) {
    std::cerr << "No supported linear scene color format found\n";
    return false;
  }

  for (VkFormat candidate : {VK_FORMAT_D24_UNORM_S8_UINT,
                             VK_FORMAT_D32_SFLOAT_S8_UINT}) {
    VkFormatProperties properties{};
    vkGetPhysicalDeviceFormatProperties(context.physical_device, candidate,
                                        &properties);
    if (properties.optimalTilingFeatures &
        VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT) {
      vk_scene_depth_format = candidate;
      break;
    }
  }
  if (vk_scene_depth_format == VK_FORMAT_UNDEFINED)
    return false;

  const VkAttachmentDescription attachments[] = {
      {
          .format = vk_scene_color_format,
          .samples = VK_SAMPLE_COUNT_1_BIT,
          .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
          .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
          .stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE,
          .stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
          .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
          .finalLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
      },
      {
          .format = vk_scene_depth_format,
          .samples = VK_SAMPLE_COUNT_1_BIT,
          .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
          .storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
          .stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE,
          .stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
          .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
          .finalLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
      },
  };
  const VkAttachmentReference color_reference = {
      .attachment = 0,
      .layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
  };
  const VkAttachmentReference depth_reference = {
      .attachment = 1,
      .layout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
  };
  const VkSubpassDescription subpass = {
      .pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS,
      .colorAttachmentCount = 1,
      .pColorAttachments = &color_reference,
      .pDepthStencilAttachment = &depth_reference,
  };
  const VkSubpassDependency dependencies[] = {
      {
          .srcSubpass = VK_SUBPASS_EXTERNAL,
          .dstSubpass = 0,
          .srcStageMask = VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
                           VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
          .dstStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT |
                          VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT,
          .srcAccessMask = VK_ACCESS_SHADER_READ_BIT,
          .dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT |
                           VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
      },
      {
          .srcSubpass = 0,
          .dstSubpass = VK_SUBPASS_EXTERNAL,
          .srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
          .dstStageMask = VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
          .srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
          .dstAccessMask = VK_ACCESS_SHADER_READ_BIT,
      },
  };
  const VkRenderPassCreateInfo create_info = {
      .sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO,
      .attachmentCount = 2,
      .pAttachments = attachments,
      .subpassCount = 1,
      .pSubpasses = &subpass,
      .dependencyCount = 2,
      .pDependencies = dependencies,
  };
  return vkCreateRenderPass(context.device, &create_info, nullptr,
                            &vk_scene_render_pass) == VK_SUCCESS;
}

bool create_scene_target(VkExtent2D extent) {
  auto &context = graphics::internal::context;
  destroy_scene_target();

  const VkImageCreateInfo image_info = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .imageType = VK_IMAGE_TYPE_2D,
      .format = vk_scene_color_format,
      .extent = {extent.width, extent.height, 1},
      .mipLevels = 1,
      .arrayLayers = 1,
      .samples = VK_SAMPLE_COUNT_1_BIT,
      .tiling = VK_IMAGE_TILING_OPTIMAL,
      .usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
               VK_IMAGE_USAGE_SAMPLED_BIT,
      .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
      .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
  };
  VmaAllocationCreateInfo allocation_info = {};
  allocation_info.usage = VMA_MEMORY_USAGE_AUTO;
  if (vmaCreateImage(context.allocator, &image_info, &allocation_info,
                     &vk_scene_color_image, &vk_scene_color_allocation,
                     nullptr) != VK_SUCCESS)
    return false;

  VkImageCreateInfo depth_info = image_info;
  depth_info.format = vk_scene_depth_format;
  depth_info.usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
  if (vmaCreateImage(context.allocator, &depth_info, &allocation_info,
                     &vk_scene_depth_image, &vk_scene_depth_allocation,
                     nullptr) != VK_SUCCESS)
    return false;

  VkImageViewCreateInfo view_info = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
      .image = vk_scene_color_image,
      .viewType = VK_IMAGE_VIEW_TYPE_2D,
      .format = vk_scene_color_format,
      .subresourceRange = {.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
                           .levelCount = 1,
                           .layerCount = 1},
  };
  if (vkCreateImageView(context.device, &view_info, nullptr,
                        &vk_scene_color_view) != VK_SUCCESS)
    return false;
  view_info.image = vk_scene_depth_image;
  view_info.format = depth_info.format;
  view_info.subresourceRange.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT;
  if (vkCreateImageView(context.device, &view_info, nullptr,
                        &vk_scene_depth_view) != VK_SUCCESS)
    return false;

  const VkImageView attachments[] = {vk_scene_color_view, vk_scene_depth_view};
  const VkFramebufferCreateInfo framebuffer_info = {
      .sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO,
      .renderPass = vk_scene_render_pass,
      .attachmentCount = 2,
      .pAttachments = attachments,
      .width = extent.width,
      .height = extent.height,
      .layers = 1,
  };
  if (vkCreateFramebuffer(context.device, &framebuffer_info, nullptr,
                          &vk_scene_framebuffer) != VK_SUCCESS)
    return false;

  const VkDescriptorImageInfo descriptor_image = {
      .sampler = vk_post_sampler,
      .imageView = vk_scene_color_view,
      .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
  };
  const VkWriteDescriptorSet write = {
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
      .dstSet = vk_post_descriptor_set,
      .dstBinding = 0,
      .descriptorCount = 1,
      .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
      .pImageInfo = &descriptor_image,
  };
  vkUpdateDescriptorSets(context.device, 1, &write, 0, nullptr);
  vk_scene_extent = extent;
  return true;
}

void destroy_shadow_map(ShadowMap &shadow_map) {
  auto &context = graphics::internal::context;
  if (shadow_map.imgui_descriptor_set != VK_NULL_HANDLE) {
    ImGui_ImplVulkan_RemoveTexture(shadow_map.imgui_descriptor_set);
    shadow_map.imgui_descriptor_set = VK_NULL_HANDLE;
  }
  if (shadow_map.view != VK_NULL_HANDLE)
    vkDestroyImageView(context.device, shadow_map.view, nullptr);
  if (shadow_map.image != VK_NULL_HANDLE)
    vmaDestroyImage(context.allocator, shadow_map.image, shadow_map.allocation);
  shadow_map.view = VK_NULL_HANDLE;
  shadow_map.image = VK_NULL_HANDLE;
  shadow_map.allocation = nullptr;
  shadow_map.initialized = false;
}

bool create_shadow_map(ShadowMap &shadow_map) {
  auto &context = graphics::internal::context;
  const VkImageCreateInfo image_info = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .imageType = VK_IMAGE_TYPE_2D,
      .format = vk_shadow_depth_format,
      .extent = {shadow_map.resolution, shadow_map.resolution, 1},
      .mipLevels = 1,
      .arrayLayers = 1,
      .samples = VK_SAMPLE_COUNT_1_BIT,
      .tiling = VK_IMAGE_TILING_OPTIMAL,
      .usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT |
               VK_IMAGE_USAGE_SAMPLED_BIT,
      .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
      .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
  };
  const VmaAllocationCreateInfo allocation_info = {
      .usage = VMA_MEMORY_USAGE_AUTO,
  };
  if (vmaCreateImage(context.allocator, &image_info, &allocation_info,
                     &shadow_map.image, &shadow_map.allocation,
                     nullptr) != VK_SUCCESS)
    return false;

  const VkImageViewCreateInfo view_info = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
      .image = shadow_map.image,
      .viewType = VK_IMAGE_VIEW_TYPE_2D,
      .format = vk_shadow_depth_format,
      .subresourceRange = {.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT,
                           .levelCount = 1,
                           .layerCount = 1},
  };
  return vkCreateImageView(context.device, &view_info, nullptr,
                           &shadow_map.view) == VK_SUCCESS;
}

bool create_shadow_resources() {
  auto &context = graphics::internal::context;
  for (VkFormat candidate : {VK_FORMAT_D32_SFLOAT,
                             VK_FORMAT_D24_UNORM_S8_UINT,
                             VK_FORMAT_D16_UNORM}) {
    VkFormatProperties properties{};
    vkGetPhysicalDeviceFormatProperties(context.physical_device, candidate,
                                        &properties);
    const VkFormatFeatureFlags required =
        VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT |
        VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT;
    if ((properties.optimalTilingFeatures & required) == required) {
      vk_shadow_depth_format = candidate;
      break;
    }
  }
  if (vk_shadow_depth_format == VK_FORMAT_UNDEFINED)
    return false;

  const VkSamplerCreateInfo sampler_info = {
      .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
      .magFilter = VK_FILTER_LINEAR,
      .minFilter = VK_FILTER_LINEAR,
      .mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST,
      .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER,
      .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER,
      .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER,
      .compareEnable = VK_TRUE,
      .compareOp = VK_COMPARE_OP_LESS,
      .maxLod = 0.0f,
      .borderColor = VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE,
  };
  if (vkCreateSampler(context.device, &sampler_info, nullptr,
                      &vk_shadow_sampler) != VK_SUCCESS)
    return false;

  return create_shadow_map(vk_sun_shadow) && create_shadow_map(vk_spot_shadow);
}

bool create_pipeline(const char *vert_path, const char *frag_path,
                     VkPrimitiveTopology topology, VkCullModeFlags cull_mode,
                     VkPipelineLayout pipeline_layout, VkRenderPass render_pass,
                     bool has_vertex_input, bool depth_test,
                     VkPipeline *out_pipeline) {
  auto &context = graphics::internal::context;

  VkShaderModule vert_module = create_shader_module(vert_path);
  VkShaderModule frag_module = create_shader_module(frag_path);
  if (vert_module == VK_NULL_HANDLE || frag_module == VK_NULL_HANDLE) {
    if (vert_module != VK_NULL_HANDLE)
      vkDestroyShaderModule(context.device, vert_module, nullptr);
    if (frag_module != VK_NULL_HANDLE)
      vkDestroyShaderModule(context.device, frag_module, nullptr);
    return false;
  }

  const VkPipelineShaderStageCreateInfo shader_stages[] = {
      {
          .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
          .stage = VK_SHADER_STAGE_VERTEX_BIT,
          .module = vert_module,
          .pName = "main",
      },
      {
          .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
          .stage = VK_SHADER_STAGE_FRAGMENT_BIT,
          .module = frag_module,
          .pName = "main",
      },
  };

  const VkVertexInputBindingDescription vertex_binding = {
      .binding = 0,
      .stride = sizeof(Vertex),
      .inputRate = VK_VERTEX_INPUT_RATE_VERTEX,
  };

  const VkVertexInputAttributeDescription vertex_attributes[] = {
      {
          .location = 0,
          .binding = 0,
          .format = VK_FORMAT_R32G32B32_SFLOAT,
          .offset = offsetof(Vertex, position),
      },
      {
          .location = 1,
          .binding = 0,
          .format = VK_FORMAT_R32G32B32_SFLOAT,
          .offset = offsetof(Vertex, normal),
      },
      {
          .location = 2,
          .binding = 0,
          .format = VK_FORMAT_R32G32_SFLOAT,
          .offset = offsetof(Vertex, uv),
      },
  };

  const VkPipelineVertexInputStateCreateInfo vertex_input = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
      .vertexBindingDescriptionCount = has_vertex_input ? 1u : 0u,
      .pVertexBindingDescriptions = &vertex_binding,
      .vertexAttributeDescriptionCount = has_vertex_input ? 3u : 0u,
      .pVertexAttributeDescriptions = vertex_attributes,
  };

  const VkPipelineInputAssemblyStateCreateInfo input_assembly = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
      .topology = topology,
  };

  const VkPipelineViewportStateCreateInfo viewport_state = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
      .viewportCount = 1,
      .scissorCount = 1,
  };

  const VkPipelineRasterizationStateCreateInfo rasterization = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
      .polygonMode = VK_POLYGON_MODE_FILL,
      .cullMode = cull_mode,
      .frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE,
      .lineWidth = 1.0f,
  };

  const VkPipelineMultisampleStateCreateInfo multisample = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
      .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
  };

  const VkPipelineDepthStencilStateCreateInfo depth_stencil = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
      .depthTestEnable = depth_test ? VK_TRUE : VK_FALSE,
      .depthWriteEnable = depth_test ? VK_TRUE : VK_FALSE,
      .depthCompareOp = VK_COMPARE_OP_LESS,
  };

  const VkPipelineColorBlendAttachmentState color_blend_attachment = {
      .blendEnable = VK_FALSE,
      .colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                        VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT,
  };

  const VkPipelineColorBlendStateCreateInfo color_blend = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
      .attachmentCount = 1,
      .pAttachments = &color_blend_attachment,
  };

  const VkDynamicState dynamic_states[] = {
      VK_DYNAMIC_STATE_VIEWPORT,
      VK_DYNAMIC_STATE_SCISSOR,
  };

  const VkPipelineDynamicStateCreateInfo dynamic_state = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
      .dynamicStateCount = 2,
      .pDynamicStates = dynamic_states,
  };

  const VkGraphicsPipelineCreateInfo pipeline_info = {
      .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
      .stageCount = 2,
      .pStages = shader_stages,
      .pVertexInputState = &vertex_input,
      .pInputAssemblyState = &input_assembly,
      .pViewportState = &viewport_state,
      .pRasterizationState = &rasterization,
      .pMultisampleState = &multisample,
      .pDepthStencilState = &depth_stencil,
      .pColorBlendState = &color_blend,
      .pDynamicState = &dynamic_state,
      .layout = pipeline_layout,
      .renderPass = render_pass,
      .subpass = 0,
  };

  const VkResult result = vkCreateGraphicsPipelines(
      context.device, VK_NULL_HANDLE, 1, &pipeline_info, nullptr, out_pipeline);

  vkDestroyShaderModule(context.device, vert_module, nullptr);
  vkDestroyShaderModule(context.device, frag_module, nullptr);

  if (result != VK_SUCCESS) {
    std::cerr << "Failed to create graphics pipeline\n";
    return false;
  }

  return true;
}

bool create_shadow_pipeline() {
  auto &context = graphics::internal::context;
  VkShaderModule vert_module = create_shader_module("shaders/shadow.vert.spv");
  if (vert_module == VK_NULL_HANDLE)
    return false;

  const VkPipelineShaderStageCreateInfo shader_stage = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
      .stage = VK_SHADER_STAGE_VERTEX_BIT,
      .module = vert_module,
      .pName = "main",
  };
  const VkVertexInputBindingDescription vertex_binding = {
      .binding = 0,
      .stride = sizeof(Vertex),
      .inputRate = VK_VERTEX_INPUT_RATE_VERTEX,
  };
  const VkVertexInputAttributeDescription vertex_attribute = {
      .location = 0,
      .binding = 0,
      .format = VK_FORMAT_R32G32B32_SFLOAT,
      .offset = offsetof(Vertex, position),
  };
  const VkPipelineVertexInputStateCreateInfo vertex_input = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
      .vertexBindingDescriptionCount = 1,
      .pVertexBindingDescriptions = &vertex_binding,
      .vertexAttributeDescriptionCount = 1,
      .pVertexAttributeDescriptions = &vertex_attribute,
  };
  const VkPipelineInputAssemblyStateCreateInfo input_assembly = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
      .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
  };
  const VkPipelineViewportStateCreateInfo viewport_state = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
      .viewportCount = 1,
      .scissorCount = 1,
  };
  const VkPipelineRasterizationStateCreateInfo rasterization = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
      .polygonMode = VK_POLYGON_MODE_FILL,
      .cullMode = VK_CULL_MODE_NONE,
      .frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE,
      .depthBiasEnable = VK_TRUE,
      .lineWidth = 1.0f,
  };
  const VkPipelineMultisampleStateCreateInfo multisample = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
      .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
  };
  const VkPipelineDepthStencilStateCreateInfo depth_stencil = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
      .depthTestEnable = VK_TRUE,
      .depthWriteEnable = VK_TRUE,
      .depthCompareOp = VK_COMPARE_OP_LESS,
  };
  const VkDynamicState dynamic_states[] = {
      VK_DYNAMIC_STATE_VIEWPORT,
      VK_DYNAMIC_STATE_SCISSOR,
      VK_DYNAMIC_STATE_DEPTH_BIAS,
  };
  const VkPipelineDynamicStateCreateInfo dynamic_state = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
      .dynamicStateCount = 3,
      .pDynamicStates = dynamic_states,
  };
  const VkPipelineRenderingCreateInfo rendering_info = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
      .colorAttachmentCount = 0,
      .depthAttachmentFormat = vk_shadow_depth_format,
  };
  const VkGraphicsPipelineCreateInfo pipeline_info = {
      .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
      .pNext = &rendering_info,
      .stageCount = 1,
      .pStages = &shader_stage,
      .pVertexInputState = &vertex_input,
      .pInputAssemblyState = &input_assembly,
      .pViewportState = &viewport_state,
      .pRasterizationState = &rasterization,
      .pMultisampleState = &multisample,
      .pDepthStencilState = &depth_stencil,
      .pDynamicState = &dynamic_state,
      .layout = vk_shadow_pipeline_layout,
      .renderPass = VK_NULL_HANDLE,
  };

  const VkResult result = vkCreateGraphicsPipelines(
      context.device, VK_NULL_HANDLE, 1, &pipeline_info, nullptr,
      &vk_pipeline_shadow);
  vkDestroyShaderModule(context.device, vert_module, nullptr);
  if (result != VK_SUCCESS) {
    std::cerr << "Failed to create dynamic-rendering shadow pipeline\n";
    return false;
  }
  return true;
}

bool create_graphics_pipelines() {
  auto &context = graphics::internal::context;

  const VkDescriptorSetLayout object_set_layouts[] = {
      vk_scene_set_layout, vk_material_set_layout};
  const VkPushConstantRange effect_push_range = {
      .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
      .offset = 0,
      .size = sizeof(EffectPushConstants),
  };
  const VkPipelineLayoutCreateInfo object_layout_info = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
      .setLayoutCount = 2,
      .pSetLayouts = object_set_layouts,
      .pushConstantRangeCount = 1,
      .pPushConstantRanges = &effect_push_range,
  };
  if (vkCreatePipelineLayout(context.device, &object_layout_info, nullptr,
                             &vk_pipeline_layout) != VK_SUCCESS) {
    std::cerr << "Failed to create object pipeline layout\n";
    return false;
  }

  const VkPushConstantRange shadow_push_range = {
      .stageFlags = VK_SHADER_STAGE_VERTEX_BIT,
      .offset = 0,
      .size = sizeof(glm::mat4),
  };
  const VkPipelineLayoutCreateInfo shadow_layout_info = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
      .setLayoutCount = 2,
      .pSetLayouts = object_set_layouts,
      .pushConstantRangeCount = 1,
      .pPushConstantRanges = &shadow_push_range,
  };
  if (vkCreatePipelineLayout(context.device, &shadow_layout_info, nullptr,
                             &vk_shadow_pipeline_layout) != VK_SUCCESS)
    return false;

  const VkDescriptorSetLayout gizmo_set_layouts[] = {
      vk_scene_set_layout, vk_gizmo_set_layout};
  const VkPipelineLayoutCreateInfo gizmo_layout_info = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
      .setLayoutCount = 2,
      .pSetLayouts = gizmo_set_layouts,
  };
  if (vkCreatePipelineLayout(context.device, &gizmo_layout_info, nullptr,
                             &vk_gizmo_pipeline_layout) != VK_SUCCESS)
    return false;

  const VkPipelineLayoutCreateInfo post_layout_info = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
      .setLayoutCount = 1,
      .pSetLayouts = &vk_post_set_layout,
  };
  if (vkCreatePipelineLayout(context.device, &post_layout_info, nullptr,
                             &vk_post_pipeline_layout) != VK_SUCCESS)
    return false;

  if (!create_pipeline("shaders/lighting.vert.spv", "shaders/lighting.frag.spv",
                       VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
                       VK_CULL_MODE_BACK_BIT, vk_pipeline_layout,
                       vk_scene_render_pass, true, true, &vk_pipeline_lit))
    return false;

  if (!create_pipeline("shaders/lighting.vert.spv", "shaders/unlit.frag.spv",
                       VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
                       VK_CULL_MODE_BACK_BIT, vk_gizmo_pipeline_layout,
                       vk_scene_render_pass, true, true, &vk_pipeline_unlit))
    return false;

  if (!create_pipeline("shaders/lighting.vert.spv", "shaders/unlit.frag.spv",
                       VK_PRIMITIVE_TOPOLOGY_LINE_LIST, VK_CULL_MODE_NONE,
                       vk_gizmo_pipeline_layout, vk_scene_render_pass, true,
                       true, &vk_pipeline_lines))
    return false;

  if (!create_pipeline("shaders/post.vert.spv", "shaders/post.frag.spv",
                       VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, VK_CULL_MODE_NONE,
                       vk_post_pipeline_layout, context.render_pass, false,
                       false, &vk_pipeline_post))
    return false;

  return create_shadow_pipeline();
}

void write_buffer_descriptor(
    VkDescriptorSet set, uint32_t binding, VkBuffer buffer, VkDeviceSize offset,
    VkDeviceSize range,
    VkDescriptorType descriptor_type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER) {
  const VkDescriptorBufferInfo buffer_info = {
      .buffer = buffer,
      .offset = offset,
      .range = range,
  };

  const VkWriteDescriptorSet write = {
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
      .dstSet = set,
      .dstBinding = binding,
      .descriptorCount = 1,
      .descriptorType = descriptor_type,
      .pBufferInfo = &buffer_info,
  };

  vkUpdateDescriptorSets(graphics::internal::context.device, 1, &write, 0,
                         nullptr);
}

bool allocate_descriptor_set(VkDescriptorSetLayout layout,
                             VkDescriptorSet *set) {
  const VkDescriptorSetAllocateInfo allocate_info = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
      .descriptorPool = vk_descriptor_pool,
      .descriptorSetCount = 1,
      .pSetLayouts = &layout,
  };
  return vkAllocateDescriptorSets(graphics::internal::context.device,
                                  &allocate_info, set) == VK_SUCCESS;
}

bool create_descriptor_stuff() {
  auto &context = graphics::internal::context;

  const VkDescriptorSetLayoutBinding scene_bindings[] = {
      {
          .binding = 0,
          .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
          .descriptorCount = 1,
          .stageFlags =
              VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
      },
      {
          .binding = 1,
          .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
          .descriptorCount = 1,
          .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
      },
      {
          .binding = 2,
          .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
          .descriptorCount = 1,
          .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
      },
      {
          .binding = 3,
          .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
          .descriptorCount = 1,
          .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
      },
      {
          .binding = 4,
          .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
          .descriptorCount = 1,
          .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
      },
  };
  const VkDescriptorSetLayoutCreateInfo scene_layout_info = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .bindingCount = 5,
      .pBindings = scene_bindings,
  };
  if (vkCreateDescriptorSetLayout(context.device, &scene_layout_info, nullptr,
                                  &vk_scene_set_layout) != VK_SUCCESS)
    return false;

  const VkDescriptorSetLayoutBinding material_bindings[] = {
      {
          .binding = 0,
          .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC,
          .descriptorCount = 1,
          .stageFlags =
              VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
      },
      {
          .binding = 1,
          .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
          .descriptorCount = 1,
          .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
      },
      {
          .binding = 2,
          .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
          .descriptorCount = 1,
          .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
      },
      {
          .binding = 3,
          .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
          .descriptorCount = 1,
          .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
      },
  };
  const VkDescriptorSetLayoutCreateInfo material_layout_info = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .bindingCount = 4,
      .pBindings = material_bindings,
  };
  if (vkCreateDescriptorSetLayout(context.device, &material_layout_info, nullptr,
                                  &vk_material_set_layout) != VK_SUCCESS)
    return false;

  const VkDescriptorSetLayoutBinding gizmo_binding = {
      .binding = 0,
      .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
      .descriptorCount = 1,
      .stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
  };
  const VkDescriptorSetLayoutCreateInfo gizmo_layout_info = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .bindingCount = 1,
      .pBindings = &gizmo_binding,
  };
  if (vkCreateDescriptorSetLayout(context.device, &gizmo_layout_info, nullptr,
                                  &vk_gizmo_set_layout) != VK_SUCCESS)
    return false;

  const VkDescriptorSetLayoutBinding post_bindings[] = {
      {
          .binding = 0,
          .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
          .descriptorCount = 1,
          .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
      },
      {
          .binding = 1,
          .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
          .descriptorCount = 1,
          .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
      },
  };
  const VkDescriptorSetLayoutCreateInfo post_layout_info = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .bindingCount = 2,
      .pBindings = post_bindings,
  };
  if (vkCreateDescriptorSetLayout(context.device, &post_layout_info, nullptr,
                                  &vk_post_set_layout) != VK_SUCCESS)
    return false;

  const uint32_t material_count = uint32_t(materials.size());
  const VkDescriptorPoolSize pool_sizes[] = {
      {.type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
       .descriptorCount = GIZMO_SLOT_COUNT + 2},
      {.type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC,
       .descriptorCount = material_count},
      {.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 2},
      {.type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
       .descriptorCount = material_count * 3 + 3},
  };
  const VkDescriptorPoolCreateInfo pool_info = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
      .maxSets = material_count + GIZMO_SLOT_COUNT + 2,
      .poolSizeCount = 4,
      .pPoolSizes = pool_sizes,
  };
  if (vkCreateDescriptorPool(context.device, &pool_info, nullptr,
                             &vk_descriptor_pool) != VK_SUCCESS) {
    std::cerr << "Failed to create descriptor pool\n";
    return false;
  }

  if (!allocate_descriptor_set(vk_post_set_layout, &vk_post_descriptor_set))
    return false;
  write_buffer_descriptor(vk_post_descriptor_set, 1, vk_post_uniform_buffer, 0,
                          sizeof(PostProcessData));

  if (!allocate_descriptor_set(vk_scene_set_layout, &vk_scene_descriptor_set)) {
    std::cerr << "Failed to allocate scene descriptor set\n";
    return false;
  }
  write_buffer_descriptor(vk_scene_descriptor_set, 0, vk_scene_uniform_buffer, 0,
                          sizeof(SceneData));

  const VkDescriptorBufferInfo point_lights_info = {
      .buffer = vk_point_lights_buffer,
      .offset = 0,
      .range = sizeof(GpuPointLight) * MAX_LIGHTS,
  };
  const VkDescriptorBufferInfo spot_lights_info = {
      .buffer = vk_spot_lights_buffer,
      .offset = 0,
      .range = sizeof(GpuSpotLight) * MAX_LIGHTS,
  };
  const VkWriteDescriptorSet light_writes[] = {
      {
          .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
          .dstSet = vk_scene_descriptor_set,
          .dstBinding = 1,
          .descriptorCount = 1,
          .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
          .pBufferInfo = &point_lights_info,
      },
      {
          .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
          .dstSet = vk_scene_descriptor_set,
          .dstBinding = 2,
          .descriptorCount = 1,
          .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
          .pBufferInfo = &spot_lights_info,
      },
  };
  vkUpdateDescriptorSets(context.device, 2, light_writes, 0, nullptr);

  const VkDescriptorImageInfo shadow_images[] = {
      {
          .sampler = vk_shadow_sampler,
          .imageView = vk_sun_shadow.view,
          .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
      },
      {
          .sampler = vk_shadow_sampler,
          .imageView = vk_spot_shadow.view,
          .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
      },
  };
  const VkWriteDescriptorSet shadow_writes[] = {
      {
          .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
          .dstSet = vk_scene_descriptor_set,
          .dstBinding = 3,
          .descriptorCount = 1,
          .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
          .pImageInfo = &shadow_images[0],
      },
      {
          .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
          .dstSet = vk_scene_descriptor_set,
          .dstBinding = 4,
          .descriptorCount = 1,
          .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
          .pImageInfo = &shadow_images[1],
      },
  };
  vkUpdateDescriptorSets(context.device, 2, shadow_writes, 0, nullptr);

  for (auto &material : materials) {
    if (!allocate_descriptor_set(vk_material_set_layout,
                                 &material.descriptor_set)) {
      std::cerr << "Failed to allocate material descriptor set\n";
      return false;
    }
    write_buffer_descriptor(material.descriptor_set, 0,
                            vk_object_uniform_buffer, 0, sizeof(ObjectData),
                            VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC);

    const VkDescriptorImageInfo image_infos[] = {
        {
            .sampler = vk_surface_sampler,
            .imageView = textures[material.albedo_texture].view,
            .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
        },
        {
            .sampler = vk_surface_sampler,
            .imageView = textures[material.specular_texture].view,
            .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
        },
        {
            .sampler = vk_surface_sampler,
            .imageView = textures[material.emissive_texture].view,
            .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
        },
    };
    const VkWriteDescriptorSet texture_write = {
        .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
        .dstSet = material.descriptor_set,
        .dstBinding = 1,
        .descriptorCount = 3,
        .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
        .pImageInfo = image_infos,
    };
    vkUpdateDescriptorSets(context.device, 1, &texture_write, 0, nullptr);
  }

  for (uint32_t i = 0; i < GIZMO_SLOT_COUNT; ++i) {
    if (!allocate_descriptor_set(vk_gizmo_set_layout,
                                 &vk_gizmo_descriptor_sets[i])) {
      std::cerr << "Failed to allocate gizmo descriptor set #" << i << '\n';
      return false;
    }
    write_buffer_descriptor(vk_gizmo_descriptor_sets[i], 0,
                            vk_gizmo_uniform_buffer, i * vk_gizmo_slot_stride,
                            sizeof(ObjectData));
  }

  return true;
}

void write_gizmo_slot(uint32_t slot, const glm::mat4 &model,
                      const glm::vec3 &color) {
  const ObjectData data = {
      .model = model,
      .normal_matrix = glm::transpose(glm::inverse(model)),
      .albedo = glm::vec4(color, 1.0f),
      .specular = glm::vec4(0.0f, 0.0f, 0.0f, 1.0f),
  };

  char *dst =
      static_cast<char *>(vk_gizmo_uniform_mapped) + slot * vk_gizmo_slot_stride;
  std::memcpy(dst, &data, sizeof(data));
}

void build_spot_cone_lines(const SpotLightState &light) {
  const glm::vec3 apex = light.position;
  const glm::vec3 dir = glm::normalize(light.direction);
  constexpr float DISTANCE = 1.2f;
  constexpr int SEGMENTS = 16;

  const float radius = std::tan(glm::radians(light.outer_angle)) * DISTANCE;
  const glm::vec3 center = apex + dir * DISTANCE;

  glm::vec3 side =
      glm::abs(dir.y) < 0.99f
          ? glm::normalize(glm::cross(dir, glm::vec3(0.0f, 1.0f, 0.0f)))
          : glm::vec3(1.0f, 0.0f, 0.0f);
  const glm::vec3 up = glm::normalize(glm::cross(side, dir));

  auto push_line = [&](glm::vec3 a, glm::vec3 b) {
    if (vk_lines_vertex_count + 2 > vk_lines_vertex_capacity)
      return;
    Vertex *dst =
        static_cast<Vertex *>(vk_lines_vertex_mapped) + vk_lines_vertex_count;
    dst[0] = {a, glm::vec3(0.0f)};
    dst[1] = {b, glm::vec3(0.0f)};
    vk_lines_vertex_count += 2;
  };

  for (int i = 0; i < SEGMENTS; ++i) {
    const float a0 = glm::two_pi<float>() * float(i) / SEGMENTS;
    const float a1 = glm::two_pi<float>() * float(i + 1) / SEGMENTS;

    const glm::vec3 p0 =
        center + radius * (std::cos(a0) * side + std::sin(a0) * up);
    const glm::vec3 p1 =
        center + radius * (std::cos(a1) * side + std::sin(a1) * up);

    push_line(apex, p0);
    push_line(p0, p1);
  }
}

glm::vec3 normalized_or(const glm::vec3 &value, const glm::vec3 &fallback) {
  return glm::dot(value, value) > 1e-8f ? glm::normalize(value) : fallback;
}

void render_shadow_map(VkCommandBuffer command_buffer, ShadowMap &shadow_map,
                       const glm::mat4 &light_view_proj) {
  VkImageMemoryBarrier barrier = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
      .srcAccessMask = shadow_map.initialized
                           ? VkAccessFlags{VK_ACCESS_SHADER_READ_BIT}
                           : VkAccessFlags{0},
      .dstAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
                       VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
      .oldLayout = shadow_map.initialized
                       ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL
                       : VK_IMAGE_LAYOUT_UNDEFINED,
      .newLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
      .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .image = shadow_map.image,
      .subresourceRange = {.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT,
                           .levelCount = 1,
                           .layerCount = 1},
  };
  vkCmdPipelineBarrier(
      command_buffer,
      shadow_map.initialized ? VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT
                             : VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
      VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT |
          VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT,
      0, 0, nullptr, 0, nullptr, 1, &barrier);

  const VkRenderingAttachmentInfo depth_attachment = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
      .imageView = shadow_map.view,
      .imageLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
      .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
      .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      .clearValue = {.depthStencil = {1.0f, 0}},
  };
  const VkRenderingInfo rendering_info = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .renderArea = {.extent = {shadow_map.resolution, shadow_map.resolution}},
      .layerCount = 1,
      .colorAttachmentCount = 0,
      .pDepthAttachment = &depth_attachment,
  };
  vkCmdBeginRendering(command_buffer, &rendering_info);

  const VkViewport viewport = {
      .width = float(shadow_map.resolution),
      .height = float(shadow_map.resolution),
      .minDepth = 0.0f,
      .maxDepth = 1.0f,
  };
  const VkRect2D scissor = {
      .extent = {shadow_map.resolution, shadow_map.resolution},
  };
  vkCmdSetViewport(command_buffer, 0, 1, &viewport);
  vkCmdSetScissor(command_buffer, 0, 1, &scissor);
  vkCmdSetDepthBias(command_buffer, state.shadows.depth_bias, 0.0f,
                    state.shadows.slope_bias);
  vkCmdBindPipeline(command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS,
                    vk_pipeline_shadow);
  vkCmdPushConstants(command_buffer, vk_shadow_pipeline_layout,
                     VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(light_view_proj),
                     &light_view_proj);

  for (size_t i = 0; i < objects.size(); ++i) {
    const auto &object = objects[i];
    const VkDescriptorSet descriptor_sets[] = {
        vk_scene_descriptor_set,
        materials[size_t(object.material_index)].descriptor_set,
    };
    const uint32_t dynamic_offset = uint32_t(i * vk_object_uniform_stride);
    vkCmdBindDescriptorSets(command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS,
                            vk_shadow_pipeline_layout, 0, 2, descriptor_sets, 1,
                            &dynamic_offset);
    const VkDeviceSize offset = 0;
    vkCmdBindVertexBuffers(command_buffer, 0, 1, &object.vertex_buffer, &offset);
    vkCmdBindIndexBuffer(command_buffer, object.index_buffer, 0,
                         VK_INDEX_TYPE_UINT32);
    vkCmdDrawIndexed(command_buffer, uint32_t(object.mesh.indices.size()), 1, 0,
                     0, 0);
  }

  vkCmdEndRendering(command_buffer);

  barrier.srcAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
  barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
  barrier.oldLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL;
  barrier.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
  vkCmdPipelineBarrier(command_buffer, VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT,
                       VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 0, nullptr, 0,
                       nullptr, 1, &barrier);
  shadow_map.initialized = true;
}

} // namespace

bool initialize() {
  struct InitializationGuard {
    bool succeeded = false;
    ~InitializationGuard() {
      if (!succeeded)
        application::shutdown();
    }
  } guard;

  struct BoxDesc {
    glm::vec3 min, max;
  };
  const BoxDesc scene_boxes[] = {
      {{-3.0f, -0.1f, -3.0f}, {3.0f, 0.0f, 3.0f}},
      {{-3.1f, 0.0f, -3.0f}, {-3.0f, 2.5f, 3.0f}},
      {{3.0f, 0.0f, -3.0f}, {3.1f, 2.5f, 3.0f}},
      {{-3.0f, 0.0f, -3.1f}, {3.0f, 2.5f, -3.0f}},
      {{-0.5f, 0.0f, -0.5f}, {0.5f, 1.0f, 0.5f}},
      {{1.0f, 0.62f, 0.2f}, {1.8f, 0.72f, 1.0f}},
      {{1.08f, 0.0f, 0.28f}, {1.16f, 0.62f, 0.36f}},
      {{1.64f, 0.0f, 0.28f}, {1.72f, 0.62f, 0.36f}},
      {{1.08f, 0.0f, 0.84f}, {1.16f, 0.62f, 0.92f}},
      {{1.64f, 0.0f, 0.84f}, {1.72f, 0.62f, 0.92f}},
  };

  objects.resize(std::size(scene_boxes));
  for (size_t i = 0; i < objects.size(); ++i) {
    objects[i].mesh = make_box_mesh(scene_boxes[i].min, scene_boxes[i].max);
    objects[i].material_index = int(i % 3);
  }
  objects[4].material_index = 3;
  objects[4].liquid_glass = true;
  gizmo_cube.mesh = make_box_mesh({-0.5f, -0.5f, -0.5f}, {0.5f, 0.5f, 0.5f});

  auto &context = graphics::internal::context;
  VkPhysicalDeviceProperties physical_properties{};
  vkGetPhysicalDeviceProperties(context.physical_device, &physical_properties);
  const VkDeviceSize alignment =
      physical_properties.limits.minUniformBufferOffsetAlignment;
  const auto align_up = [alignment](VkDeviceSize value) {
    return ((value + alignment - 1) / alignment) * alignment;
  };
  vk_object_uniform_stride = align_up(sizeof(ObjectData));
  vk_gizmo_slot_stride = align_up(sizeof(ObjectData));

  vk_scene_uniform_buffer =
      create_buffer(sizeof(SceneData), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
                    &vk_scene_uniform_allocation, &vk_scene_uniform_mapped);
  vk_object_uniform_buffer = create_buffer(
      vk_object_uniform_stride * objects.size(),
      VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, &vk_object_uniform_allocation,
      &vk_object_uniform_mapped);
  vk_post_uniform_buffer =
      create_buffer(sizeof(PostProcessData), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT,
                    &vk_post_uniform_allocation, &vk_post_uniform_mapped);
  vk_point_lights_buffer = create_buffer(
      sizeof(GpuPointLight) * MAX_LIGHTS, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
      &vk_point_lights_allocation, &vk_point_lights_mapped);
  vk_spot_lights_buffer = create_buffer(
      sizeof(GpuSpotLight) * MAX_LIGHTS, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
      &vk_spot_lights_allocation, &vk_spot_lights_mapped);
  vk_gizmo_uniform_buffer = create_buffer(
      vk_gizmo_slot_stride * GIZMO_SLOT_COUNT,
      VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, &vk_gizmo_uniform_allocation,
      &vk_gizmo_uniform_mapped);
  if (vk_scene_uniform_buffer == VK_NULL_HANDLE ||
      vk_object_uniform_buffer == VK_NULL_HANDLE ||
      vk_post_uniform_buffer == VK_NULL_HANDLE ||
      vk_point_lights_buffer == VK_NULL_HANDLE ||
      vk_spot_lights_buffer == VK_NULL_HANDLE ||
      vk_gizmo_uniform_buffer == VK_NULL_HANDLE)
    return false;

  if (!upload_static_meshes())
    return false;

  vk_lines_vertex_capacity = MAX_LIGHTS * 64;
  vk_lines_vertex_buffer =
      create_buffer(sizeof(Vertex) * vk_lines_vertex_capacity,
                    VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
                    &vk_lines_vertex_allocation, &vk_lines_vertex_mapped);
  if (vk_lines_vertex_buffer == VK_NULL_HANDLE)
    return false;
  if (!create_shadow_resources())
    return false;

  const VkSamplerCreateInfo surface_sampler_info = {
      .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
      .magFilter = VK_FILTER_LINEAR,
      .minFilter = VK_FILTER_LINEAR,
      .mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST,
      .addressModeU = VK_SAMPLER_ADDRESS_MODE_REPEAT,
      .addressModeV = VK_SAMPLER_ADDRESS_MODE_REPEAT,
      .addressModeW = VK_SAMPLER_ADDRESS_MODE_REPEAT,
      .minLod = 0.0f,
      .maxLod = 0.0f,
  };
  if (vkCreateSampler(context.device, &surface_sampler_info, nullptr,
                      &vk_surface_sampler) != VK_SUCCESS)
    return false;

  VkSamplerCreateInfo post_sampler_info = surface_sampler_info;
  post_sampler_info.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
  post_sampler_info.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
  post_sampler_info.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
  if (vkCreateSampler(context.device, &post_sampler_info, nullptr,
                      &vk_post_sampler) != VK_SUCCESS)
    return false;

  vk_sun_shadow.imgui_descriptor_set = ImGui_ImplVulkan_AddTexture(
      vk_post_sampler, vk_sun_shadow.view,
      VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
  vk_spot_shadow.imgui_descriptor_set = ImGui_ImplVulkan_AddTexture(
      vk_post_sampler, vk_spot_shadow.view,
      VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);

  const struct {
    const char *path;
    VkFormat format;
  } texture_files[] = {
      {"assets/D.jpeg", VK_FORMAT_R8G8B8A8_SRGB},
      {"assets/les.jpeg", VK_FORMAT_R8G8B8A8_SRGB},
      {"assets/meme.jpeg", VK_FORMAT_R8G8B8A8_SRGB},
      {"assets/specular_mask.png", VK_FORMAT_R8G8B8A8_UNORM},
      {"assets/emissive_grid.png", VK_FORMAT_R8G8B8A8_SRGB},
  };
  for (const auto &texture_file : texture_files) {
    Texture texture;
    if (!load_texture(texture_file.path, texture_file.format, texture))
      return false;
    textures.push_back(texture);
  }

  const uint8_t black_pixel[] = {0, 0, 0, 255};
  Texture black_linear;
  Texture black_srgb;
  if (!create_texture_from_pixels(black_pixel, 1, 1,
                                  VK_FORMAT_R8G8B8A8_UNORM, black_linear))
    return false;
  textures.push_back(black_linear);
  if (!create_texture_from_pixels(black_pixel, 1, 1,
                                  VK_FORMAT_R8G8B8A8_SRGB, black_srgb))
    return false;
  textures.push_back(black_srgb);

  materials = {
      {0, 5, 6},
      {1, 5, 6},
      {2, 5, 6},
      {0, 3, 4},
  };

  if (!create_scene_render_pass() || !create_descriptor_stuff() ||
      !create_scene_target(context.swapchain_extent) ||
      !create_graphics_pipelines())
    return false;

  guard.succeeded = true;
  return true;
}

void shutdown() {
  auto &context = graphics::internal::context;
  vkDeviceWaitIdle(context.device);

  destroy_scene_target();
  for (auto &texture : textures) {
    if (texture.view != VK_NULL_HANDLE)
      vkDestroyImageView(context.device, texture.view, nullptr);
    if (texture.image != VK_NULL_HANDLE)
      vmaDestroyImage(context.allocator, texture.image, texture.allocation);
  }
  textures.clear();
  materials.clear();

  destroy_shadow_map(vk_sun_shadow);
  destroy_shadow_map(vk_spot_shadow);
  vkDestroySampler(context.device, vk_shadow_sampler, nullptr);
  vkDestroySampler(context.device, vk_surface_sampler, nullptr);
  vkDestroySampler(context.device, vk_post_sampler, nullptr);
  vkDestroyPipeline(context.device, vk_pipeline_shadow, nullptr);
  vkDestroyPipeline(context.device, vk_pipeline_lit, nullptr);
  vkDestroyPipeline(context.device, vk_pipeline_unlit, nullptr);
  vkDestroyPipeline(context.device, vk_pipeline_lines, nullptr);
  vkDestroyPipeline(context.device, vk_pipeline_post, nullptr);
  vkDestroyPipelineLayout(context.device, vk_pipeline_layout, nullptr);
  vkDestroyPipelineLayout(context.device, vk_gizmo_pipeline_layout, nullptr);
  vkDestroyPipelineLayout(context.device, vk_post_pipeline_layout, nullptr);
  vkDestroyPipelineLayout(context.device, vk_shadow_pipeline_layout, nullptr);
  vkDestroyRenderPass(context.device, vk_scene_render_pass, nullptr);
  vkDestroyDescriptorPool(context.device, vk_descriptor_pool, nullptr);
  vkDestroyDescriptorSetLayout(context.device, vk_scene_set_layout, nullptr);
  vkDestroyDescriptorSetLayout(context.device, vk_material_set_layout, nullptr);
  vkDestroyDescriptorSetLayout(context.device, vk_gizmo_set_layout, nullptr);
  vkDestroyDescriptorSetLayout(context.device, vk_post_set_layout, nullptr);

  auto destroy_buffer = [&](VkBuffer buffer, VmaAllocation allocation) {
    if (buffer != VK_NULL_HANDLE)
      vmaDestroyBuffer(context.allocator, buffer, allocation);
  };
  destroy_buffer(vk_scene_uniform_buffer, vk_scene_uniform_allocation);
  destroy_buffer(vk_object_uniform_buffer, vk_object_uniform_allocation);
  destroy_buffer(vk_post_uniform_buffer, vk_post_uniform_allocation);
  destroy_buffer(vk_point_lights_buffer, vk_point_lights_allocation);
  destroy_buffer(vk_spot_lights_buffer, vk_spot_lights_allocation);
  destroy_buffer(vk_gizmo_uniform_buffer, vk_gizmo_uniform_allocation);
  destroy_buffer(vk_lines_vertex_buffer, vk_lines_vertex_allocation);
  destroy_buffer(gizmo_cube.vertex_buffer, gizmo_cube.vertex_allocation);
  destroy_buffer(gizmo_cube.index_buffer, gizmo_cube.index_allocation);

  for (auto &object : objects) {
    destroy_buffer(object.vertex_buffer, object.vertex_allocation);
    destroy_buffer(object.index_buffer, object.index_allocation);
  }
  objects.clear();
  gizmo_cube = {};
}

void update(double time) {
  animation_time = time;
  auto &camera = state.camera;

  ImGui::Begin("Camera");
  ImGui::DragFloat3("Position", &camera.position.x, 0.02f);
  ImGui::SliderFloat("Yaw", &camera.yaw, -180.0f, 180.0f, "%.0f deg");
  ImGui::SliderFloat("Pitch", &camera.pitch, -89.0f, 89.0f, "%.0f deg");
  ImGui::SliderFloat("FOV", &camera.fov, 20.0f, 120.0f, "%.0f deg");
  if (ImGui::Button("Reset camera")) {
    camera = CameraState{};
  }
  ImGui::End();

  ImGui::Begin("Lighting");

  ImGui::SeparatorText("Ambient");
  ImGui::ColorEdit3("Ambient color", &state.ambient_color.x);
  ImGui::SliderFloat("Ambient intensity", &state.ambient_intensity, 0.0f, 1.0f);

  ImGui::SeparatorText("Directional (sun)");
  ImGui::DragFloat3("Sun direction", &state.sun_direction.x, 0.02f);
  ImGui::ColorEdit3("Sun color", &state.sun_color.x);
  ImGui::SliderFloat("Sun intensity", &state.sun_intensity, 0.0f, 4.0f);

  ImGui::SeparatorText("Point lights");

  for (size_t i = 0; i < state.point_lights.size(); ++i) {
    auto &light = state.point_lights[i];

    if (ImGui::TreeNode(reinterpret_cast<void *>(i), "Point light #%zu", i)) {
      ImGui::DragFloat3("Position", &light.position.x, 0.02f);
      ImGui::ColorEdit3("Color", &light.color.x);
      ImGui::SliderFloat("Intensity", &light.intensity, 0.0f, 20.0f);
      if (ImGui::Button("Remove")) {
        state.point_lights.erase(state.point_lights.begin() + ptrdiff_t(i));
        ImGui::TreePop();
        break;
      }
      ImGui::TreePop();
    }
  }

  if (state.point_lights.size() < MAX_LIGHTS) {
    if (ImGui::Button("Add point light")) {
      state.point_lights.push_back(PointLightState{});
    }
  } else {
    ImGui::TextDisabled("Max %d point lights", MAX_LIGHTS);
  }

  ImGui::SeparatorText("Spot lights");

  for (size_t i = 0; i < state.spot_lights.size(); ++i) {
    auto &light = state.spot_lights[i];

    light.outer_angle = std::max(light.outer_angle, light.inner_angle);

    if (ImGui::TreeNode(reinterpret_cast<void *>(i + 64), "Spot light #%zu",
                        i)) {
      ImGui::DragFloat3("Position", &light.position.x, 0.02f);
      ImGui::DragFloat3("Direction", &light.direction.x, 0.02f);
      ImGui::ColorEdit3("Color", &light.color.x);
      ImGui::SliderFloat("Intensity", &light.intensity, 0.0f, 20.0f);
      ImGui::SliderFloat("Inner angle", &light.inner_angle, 1.0f, 85.0f,
                         "%.0f deg");
      ImGui::SliderFloat("Outer angle", &light.outer_angle, 1.0f, 85.0f,
                         "%.0f deg");
      if (ImGui::Button("Remove")) {
        state.spot_lights.erase(state.spot_lights.begin() + ptrdiff_t(i));
        ImGui::TreePop();
        break;
      }
      ImGui::TreePop();
    }
  }

  if (state.spot_lights.size() < MAX_LIGHTS) {
    if (ImGui::Button("Add spot light")) {
      state.spot_lights.push_back(SpotLightState{});
    }
  } else {
    ImGui::TextDisabled("Max %d spot lights", MAX_LIGHTS);
  }

  ImGui::Checkbox("Show light gizmos", &state.show_light_gizmos);
  ImGui::End();

  auto &shadows = state.shadows;
  ImGui::Begin("Shadow mapping");
  ImGui::Text("Depth maps: %u x %u", SHADOW_MAP_RESOLUTION,
              SHADOW_MAP_RESOLUTION);
  ImGui::Checkbox("Sun shadows", &shadows.sun_enabled);
  ImGui::SliderFloat("Sun orthographic half-size", &shadows.orthographic_size,
                     1.0f, 15.0f, "%.2f");
  ImGui::Text("Covered area: %.1f x %.1f", shadows.orthographic_size * 2.0f,
              shadows.orthographic_size * 2.0f);
  ImGui::SliderFloat("Depth bias", &shadows.depth_bias, 0.0f, 10.0f, "%.3f");
  ImGui::SliderFloat("Slope depth bias", &shadows.slope_bias, 0.0f, 5.0f,
                     "%.3f");
  ImGui::Checkbox("Selected spotlight shadows", &shadows.spot_enabled);
  if (state.spot_lights.empty()) {
    shadows.spot_index = 0;
    ImGui::TextDisabled("Add a spotlight to cast its shadow");
  } else {
    shadows.spot_index = std::clamp(
        shadows.spot_index, 0, int(state.spot_lights.size()) - 1);
    const std::string selected_name =
        "Spot light #" + std::to_string(shadows.spot_index);
    if (ImGui::BeginCombo("Shadow-casting spotlight", selected_name.c_str())) {
      for (size_t i = 0; i < state.spot_lights.size(); ++i) {
        const std::string name = "Spot light #" + std::to_string(i);
        if (ImGui::Selectable(name.c_str(), shadows.spot_index == int(i)))
          shadows.spot_index = int(i);
      }
      ImGui::EndCombo();
    }
  }
  ImGui::Checkbox("Show depth maps", &shadows.show_maps);
  ImGui::End();

  if (shadows.show_maps) {
    ImGui::SetNextWindowSize(ImVec2(550.0f, 320.0f), ImGuiCond_Always);
    ImGui::Begin("Shadow maps", &shadows.show_maps);
    constexpr float preview_size = 256.0f;
    ImGui::BeginGroup();
    ImGui::Text("Sun (orthographic)");
    ImGui::Image(vk_sun_shadow.imgui_descriptor_set,
                 ImVec2(preview_size, preview_size));
    ImGui::EndGroup();
    ImGui::SameLine();
    ImGui::BeginGroup();
    ImGui::Text("Spotlight (perspective)");
    ImGui::Image(vk_spot_shadow.imgui_descriptor_set,
                 ImVec2(preview_size, preview_size));
    ImGui::EndGroup();
    ImGui::End();
  }

  ImGui::Begin("Material");
  ImGui::ColorEdit3("Albedo", &state.material.albedo.x);
  ImGui::ColorEdit3("Specular color", &state.material.specular.x);
  ImGui::SliderFloat("Shininess", &state.material.shininess, 1.0f, 256.0f,
                     "%.0f");
  ImGui::SliderFloat("Texture scale", &state.material.texture_scale, 0.25f, 4.0f);
  ImGui::SeparatorText("Liquid glass texture waves");
  ImGui::SliderFloat("Wave amplitude", &state.material.wave_amplitude, 0.0f, 0.1f);
  ImGui::SliderFloat("Wave frequency", &state.material.wave_frequency, 1.0f, 50.0f);
  ImGui::SliderFloat("Wave speed", &state.material.wave_speed, 0.0f, 6.0f);
  ImGui::End();

  const char *material_names[] = {"D.jpeg", "les.jpeg", "meme.jpeg",
                                  "D + specular mask + emissive grid"};
  ImGui::Begin("Model materials");
  for (size_t i = 0; i < objects.size(); ++i) {
    ImGui::PushID(int(i));
    const char *label =
        i == 4 ? "Central cube" : (i < 4 ? "Room surface" : "Table part");
    ImGui::SeparatorText(label);
    ImGui::Combo("Material / albedo", &objects[i].material_index, material_names,
                 4);
    ImGui::Checkbox("Animated liquid glass", &objects[i].liquid_glass);
    ImGui::PopID();
  }
  ImGui::End();

  auto &post = state.post_process;
  ImGui::Begin("Post-processing");
  ImGui::Checkbox("Toon shading + outline", &post.toon);
  ImGui::SeparatorText("Bloom");
  ImGui::Checkbox("Enable bloom", &post.bloom);
  ImGui::SliderFloat("Brightness threshold", &post.bloom_threshold, 0.1f, 3.0f);
  ImGui::SliderFloat("Bloom intensity", &post.bloom_intensity, 0.0f, 4.0f);
  ImGui::SliderFloat("Bloom radius", &post.bloom_radius, 1.0f, 20.0f);
  ImGui::End();
}

void render(const graphics::internal::FrameData &fd) {
  auto &context = graphics::internal::context;

  if (vk_scene_extent.width != context.swapchain_extent.width ||
      vk_scene_extent.height != context.swapchain_extent.height) {
    vkDeviceWaitIdle(context.device);
    if (!create_scene_target(context.swapchain_extent)) {
      std::cerr << "Failed to resize post-processing target\n";
      const VkCommandBufferBeginInfo fallback_begin = {
          .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
      };
      if (vkBeginCommandBuffer(fd.command_buffer, &fallback_begin) ==
          VK_SUCCESS) {
        const VkClearValue fallback_clear[] = {
            {.color = {{0.02f, 0.02f, 0.03f, 1.0f}}},
            {.depthStencil = {1.0f, 0}},
        };
        const VkRenderPassBeginInfo fallback_pass = {
            .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
            .renderPass = context.render_pass,
            .framebuffer = fd.framebuffer,
            .renderArea = {.extent = context.swapchain_extent},
            .clearValueCount = 2,
            .pClearValues = fallback_clear,
        };
        vkCmdBeginRenderPass(fd.command_buffer, &fallback_pass,
                             VK_SUBPASS_CONTENTS_INLINE);
        vkCmdEndRenderPass(fd.command_buffer);
        vkEndCommandBuffer(fd.command_buffer);
      }
      return;
    }
  }

  const float aspect = float(context.swapchain_extent.width) /
                       float(context.swapchain_extent.height);

  const float yaw = glm::radians(state.camera.yaw);
  const float pitch = glm::radians(state.camera.pitch);
  const glm::vec3 forward{
      std::cos(pitch) * std::cos(yaw),
      std::sin(pitch),
      std::cos(pitch) * std::sin(yaw),
  };

  const glm::vec3 sun_direction =
      normalized_or(state.sun_direction, glm::vec3(0.0f, 1.0f, 0.0f));
  const glm::vec3 sun_up = std::abs(sun_direction.y) > 0.99f
                               ? glm::vec3(0.0f, 0.0f, 1.0f)
                               : glm::vec3(0.0f, 1.0f, 0.0f);
  const float sun_area = state.shadows.orthographic_size;
  glm::mat4 sun_projection =
      glm::ortho(-sun_area, sun_area, -sun_area, sun_area, 0.05f, 30.0f);
  sun_projection[1][1] *= -1.0f;
  const glm::mat4 sun_view_proj =
      sun_projection *
      glm::lookAt(sun_direction * 12.0f, glm::vec3(0.0f), sun_up);

  const int shadow_spot_index =
      state.spot_lights.empty()
          ? 0
          : std::clamp(state.shadows.spot_index, 0,
                       int(state.spot_lights.size()) - 1);
  const SpotLightState default_spot;
  const SpotLightState &shadow_spot = state.spot_lights.empty()
                                          ? default_spot
                                          : state.spot_lights[shadow_spot_index];
  const glm::vec3 spot_direction =
      normalized_or(shadow_spot.direction, glm::vec3(0.0f, -1.0f, 0.0f));
  const glm::vec3 spot_up = std::abs(spot_direction.y) > 0.99f
                                ? glm::vec3(0.0f, 0.0f, 1.0f)
                                : glm::vec3(0.0f, 1.0f, 0.0f);
  glm::mat4 spot_projection = glm::perspective(
      glm::radians(std::clamp(shadow_spot.outer_angle * 2.0f + 2.0f, 2.0f,
                              170.0f)),
      1.0f, 0.5f, 30.0f);
  spot_projection[1][1] *= -1.0f;
  const glm::mat4 spot_view_proj =
      spot_projection *
      glm::lookAt(shadow_spot.position, shadow_spot.position + spot_direction,
                  spot_up);

  SceneData scene_data = {
      .view =
          glm::lookAt(state.camera.position, state.camera.position + forward,
                      glm::vec3(0.0f, 1.0f, 0.0f)),
      .proj = glm::perspective(glm::radians(state.camera.fov), aspect, 0.05f,
                               100.0f),
      .sun_view_proj = sun_view_proj,
      .spot_view_proj = spot_view_proj,
      .camera_pos = glm::vec4(state.camera.position, 1.0f),
      .ambient = glm::vec4(state.ambient_color, state.ambient_intensity),
      .sun_dir = glm::vec4(sun_direction, 0.0f),
      .sun_color = glm::vec4(state.sun_color, state.sun_intensity),
      .counts = glm::ivec4(int(state.point_lights.size()),
                           int(state.spot_lights.size()),
                           state.post_process.toon ? 1 : 0, 0),
      .shadow_options = glm::ivec4(shadow_spot_index,
                                   state.shadows.sun_enabled ? 1 : 0,
                                   state.shadows.spot_enabled ? 1 : 0, 0),
  };
  scene_data.proj[1][1] *= -1.0f;

  std::memcpy(vk_scene_uniform_mapped, &scene_data, sizeof(scene_data));
  vmaFlushAllocation(context.allocator, vk_scene_uniform_allocation, 0,
                     VK_WHOLE_SIZE);

  for (size_t i = 0; i < state.point_lights.size(); ++i) {
    const auto &light = state.point_lights[i];
    const GpuPointLight gpu_light = {
        .position = glm::vec4(light.position, 1.0f),
        .color = glm::vec4(light.color, light.intensity),
    };
    static_cast<GpuPointLight *>(vk_point_lights_mapped)[i] = gpu_light;
  }

  for (size_t i = 0; i < state.spot_lights.size(); ++i) {
    const auto &light = state.spot_lights[i];
    const GpuSpotLight gpu_light = {
        .position = glm::vec4(light.position, 1.0f),
        .direction = glm::vec4(
            normalized_or(light.direction, glm::vec3(0.0f, -1.0f, 0.0f)), 0.0f),
        .color = glm::vec4(light.color, light.intensity),
        .params =
            glm::vec4(std::cos(glm::radians(light.inner_angle)),
                      std::cos(glm::radians(light.outer_angle)), 0.0f, 0.0f),
    };
    static_cast<GpuSpotLight *>(vk_spot_lights_mapped)[i] = gpu_light;
  }

  vmaFlushAllocation(context.allocator, vk_point_lights_allocation, 0,
                     VK_WHOLE_SIZE);
  vmaFlushAllocation(context.allocator, vk_spot_lights_allocation, 0,
                     VK_WHOLE_SIZE);

  const glm::mat4 object_model = glm::mat4(1.0f);
  const ObjectData object_data = {
      .model = object_model,
      .normal_matrix = glm::transpose(glm::inverse(object_model)),
      .albedo = glm::vec4(state.material.albedo, state.material.texture_scale),
      .specular = glm::vec4(state.material.specular, state.material.shininess),
  };
  for (size_t i = 0; i < objects.size(); ++i) {
    char *destination = static_cast<char *>(vk_object_uniform_mapped) +
                        i * vk_object_uniform_stride;
    std::memcpy(destination, &object_data, sizeof(object_data));
  }
  vmaFlushAllocation(context.allocator, vk_object_uniform_allocation, 0,
                     VK_WHOLE_SIZE);

  const uint32_t post_flags =
      (state.post_process.bloom ? 1u : 0u) |
      (is_srgb_format(context.swapchain_format) ? 0u : 2u);
  const PostProcessData post_data = {
      .params = glm::vec4(state.post_process.bloom_threshold,
                          state.post_process.bloom_intensity,
                          state.post_process.bloom_radius, 0.0f),
      .flags = glm::uvec4(post_flags, 0, 0, 0),
  };
  std::memcpy(vk_post_uniform_mapped, &post_data, sizeof(post_data));
  vmaFlushAllocation(context.allocator, vk_post_uniform_allocation, 0,
                     VK_WHOLE_SIZE);

  const VkCommandBufferBeginInfo begin_info = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
  };
  vkBeginCommandBuffer(fd.command_buffer, &begin_info);

  render_shadow_map(fd.command_buffer, vk_sun_shadow, sun_view_proj);
  render_shadow_map(fd.command_buffer, vk_spot_shadow, spot_view_proj);

  const VkClearValue clear_values[] = {
      {.color = {{0.02f, 0.02f, 0.03f, 1.0f}}},
      {.depthStencil = {1.0f, 0}},
  };

  const VkRenderPassBeginInfo render_pass_begin = {
      .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
      .renderPass = vk_scene_render_pass,
      .framebuffer = vk_scene_framebuffer,
      .renderArea = {.extent = context.swapchain_extent},
      .clearValueCount = 2,
      .pClearValues = clear_values,
  };

  vkCmdBeginRenderPass(fd.command_buffer, &render_pass_begin,
                       VK_SUBPASS_CONTENTS_INLINE);

  const VkViewport viewport = {
      .x = 0.0f,
      .y = 0.0f,
      .width = float(context.swapchain_extent.width),
      .height = float(context.swapchain_extent.height),
      .minDepth = 0.0f,
      .maxDepth = 1.0f,
  };
  vkCmdSetViewport(fd.command_buffer, 0, 1, &viewport);

  const VkRect2D scissor = {
      .extent = context.swapchain_extent,
  };
  vkCmdSetScissor(fd.command_buffer, 0, 1, &scissor);

  vkCmdBindPipeline(fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS,
                    vk_pipeline_lit);

  for (size_t i = 0; i < objects.size(); ++i) {
    const auto &object = objects[i];
    const EffectPushConstants effect = {
        .flags = object.liquid_glass ? 1u : 0u,
        .time = float(animation_time),
        .wave_amplitude = state.material.wave_amplitude,
        .wave_frequency = state.material.wave_frequency,
        .wave_speed = state.material.wave_speed,
    };
    vkCmdPushConstants(fd.command_buffer, vk_pipeline_layout,
                       VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(effect), &effect);

    const VkDescriptorSet descriptor_sets[] = {
        vk_scene_descriptor_set,
        materials[size_t(object.material_index)].descriptor_set,
    };
    const uint32_t dynamic_offset = uint32_t(i * vk_object_uniform_stride);
    vkCmdBindDescriptorSets(fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS,
                            vk_pipeline_layout, 0, 2, descriptor_sets, 1,
                            &dynamic_offset);

    const VkDeviceSize vertex_offset = 0;
    vkCmdBindVertexBuffers(fd.command_buffer, 0, 1, &object.vertex_buffer,
                           &vertex_offset);
    vkCmdBindIndexBuffer(fd.command_buffer, object.index_buffer, 0,
                         VK_INDEX_TYPE_UINT32);
    vkCmdDrawIndexed(fd.command_buffer, uint32_t(object.mesh.indices.size()), 1,
                     0, 0, 0);
  }

  if (state.show_light_gizmos) {
    const VkDeviceSize offset = 0;
    vkCmdBindVertexBuffers(fd.command_buffer, 0, 1, &gizmo_cube.vertex_buffer,
                           &offset);
    vkCmdBindIndexBuffer(fd.command_buffer, gizmo_cube.index_buffer, 0,
                         VK_INDEX_TYPE_UINT32);

    vkCmdBindPipeline(fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS,
                      vk_pipeline_unlit);

    for (size_t i = 0; i < state.point_lights.size(); ++i) {
      const auto &light = state.point_lights[i];
      const glm::mat4 model = glm::translate(glm::mat4(1.0f), light.position) *
                              glm::scale(glm::mat4(1.0f), glm::vec3(0.12f));

      write_gizmo_slot(uint32_t(i), model, light.color);

      const VkDescriptorSet descriptor_sets[] = {
          vk_scene_descriptor_set,
          vk_gizmo_descriptor_sets[i],
      };
      vkCmdBindDescriptorSets(
          fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS,
          vk_gizmo_pipeline_layout, 0, 2, descriptor_sets, 0, nullptr);

      vkCmdDrawIndexed(fd.command_buffer,
                       uint32_t(gizmo_cube.mesh.indices.size()), 1, 0, 0, 0);
    }

    for (size_t i = 0; i < state.spot_lights.size(); ++i) {
      const auto &light = state.spot_lights[i];
      const glm::mat4 model = glm::translate(glm::mat4(1.0f), light.position) *
                              glm::scale(glm::mat4(1.0f), glm::vec3(0.12f));

      write_gizmo_slot(MAX_LIGHTS + uint32_t(i), model, light.color);

      const VkDescriptorSet descriptor_sets[] = {
          vk_scene_descriptor_set,
          vk_gizmo_descriptor_sets[MAX_LIGHTS + i],
      };
      vkCmdBindDescriptorSets(
          fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS,
          vk_gizmo_pipeline_layout, 0, 2, descriptor_sets, 0, nullptr);

      vkCmdDrawIndexed(fd.command_buffer,
                       uint32_t(gizmo_cube.mesh.indices.size()), 1, 0, 0, 0);
    }

    vk_lines_vertex_count = 0;
    for (const auto &light : state.spot_lights) {
      build_spot_cone_lines(light);
    }

    if (vk_lines_vertex_count > 0) {
      vmaFlushAllocation(context.allocator, vk_lines_vertex_allocation, 0,
                         VK_WHOLE_SIZE);

      write_gizmo_slot(GIZMO_SLOT_COUNT - 1, glm::mat4(1.0f), glm::vec3(1.0f));

      const VkDescriptorSet descriptor_sets[] = {
          vk_scene_descriptor_set,
          vk_gizmo_descriptor_sets[GIZMO_SLOT_COUNT - 1],
      };
      vkCmdBindDescriptorSets(
          fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS,
          vk_gizmo_pipeline_layout, 0, 2, descriptor_sets, 0, nullptr);

      vkCmdBindPipeline(fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS,
                        vk_pipeline_lines);
      vkCmdBindVertexBuffers(fd.command_buffer, 0, 1, &vk_lines_vertex_buffer,
                             &offset);

      vkCmdDraw(fd.command_buffer, vk_lines_vertex_count, 1, 0, 0);
    }

    vmaFlushAllocation(context.allocator, vk_gizmo_uniform_allocation, 0,
                       VK_WHOLE_SIZE);
  }

  vkCmdEndRenderPass(fd.command_buffer);

  const VkRenderPassBeginInfo final_pass_begin = {
      .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
      .renderPass = context.render_pass,
      .framebuffer = fd.framebuffer,
      .renderArea = {.extent = context.swapchain_extent},
      .clearValueCount = 2,
      .pClearValues = clear_values,
  };
  vkCmdBeginRenderPass(fd.command_buffer, &final_pass_begin,
                       VK_SUBPASS_CONTENTS_INLINE);
  vkCmdSetViewport(fd.command_buffer, 0, 1, &viewport);
  vkCmdSetScissor(fd.command_buffer, 0, 1, &scissor);
  vkCmdBindPipeline(fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS,
                    vk_pipeline_post);
  vkCmdBindDescriptorSets(fd.command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS,
                          vk_post_pipeline_layout, 0, 1,
                          &vk_post_descriptor_set, 0, nullptr);
  vkCmdDraw(fd.command_buffer, 3, 1, 0, 0);
  vkCmdEndRenderPass(fd.command_buffer);

  vkEndCommandBuffer(fd.command_buffer);
}

} // namespace application
