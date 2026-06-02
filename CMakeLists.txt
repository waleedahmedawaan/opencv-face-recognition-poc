cmake_minimum_required(VERSION 3.16)

project(face_recognition_shared_library
    VERSION 0.1.0
    DESCRIPTION "CPU-only C++17 face recognition proof-of-concept shared library"
    LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(FRSL_BUILD_CLI "Build command-line proof-of-concept tool" ON)

find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs dnn)

add_library(frsl SHARED
    src/face_library.cpp
    src/gallery.cpp
    src/template_io.cpp
)

target_include_directories(frsl
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
)

target_link_libraries(frsl PUBLIC ${OpenCV_LIBS})

target_compile_options(frsl PRIVATE -Wall -Wextra -Wpedantic)

set_target_properties(frsl PROPERTIES
    OUTPUT_NAME frsl
    VERSION ${PROJECT_VERSION}
    SOVERSION 0
)

if(FRSL_BUILD_CLI)
    add_executable(frsl_cli tools/frsl_cli.cpp)
    target_link_libraries(frsl_cli PRIVATE frsl)
    target_compile_options(frsl_cli PRIVATE -Wall -Wextra -Wpedantic)
endif()

install(TARGETS frsl
    LIBRARY DESTINATION lib
    ARCHIVE DESTINATION lib
    RUNTIME DESTINATION bin)

install(DIRECTORY include/ DESTINATION include)

if(FRSL_BUILD_CLI)
    install(TARGETS frsl_cli RUNTIME DESTINATION bin)
endif()
