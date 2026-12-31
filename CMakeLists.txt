cmake_minimum_required(VERSION 3.22)
project(ManleyLikeEQ VERSION 0.7.0 LANGUAGES C CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")

include(FetchContent)
FetchContent_Declare(JUCE GIT_REPOSITORY https://github.com/juce-framework/JUCE.git GIT_TAG 8.0.15 GIT_SHALLOW TRUE)
FetchContent_MakeAvailable(JUCE)

juce_add_plugin(ManleyLikeEQ
    PRODUCT_NAME "ManleyLike EQ"
    COMPANY_NAME "1SD"
    PLUGIN_MANUFACTURER_CODE Dart
    PLUGIN_CODE Mleq
    FORMATS VST3
    VST3_CATEGORIES Fx EQ)

juce_add_binary_data(Artwork SOURCES
    assets/panel.png assets/knob.png assets/bandwidth.png assets/sel5.png assets/sel11.png
    assets/output.png assets/threshold.png assets/limit.png assets/bypass.png assets/lamp.png)
set_target_properties(Artwork PROPERTIES POSITION_INDEPENDENT_CODE TRUE)

target_sources(ManleyLikeEQ PRIVATE src/Plugin.cpp)
target_compile_definitions(ManleyLikeEQ PUBLIC JUCE_WEB_BROWSER=0 JUCE_USE_CURL=0 JUCE_VST3_CAN_REPLACE_VST2=0)
target_link_libraries(ManleyLikeEQ
    PRIVATE Artwork juce::juce_audio_utils juce::juce_dsp
    PUBLIC juce::juce_recommended_config_flags juce::juce_recommended_lto_flags juce::juce_recommended_warning_flags)

enable_testing()
add_executable(dsp_tests tests/test_dsp.cpp)
add_test(NAME dsp COMMAND dsp_tests)
