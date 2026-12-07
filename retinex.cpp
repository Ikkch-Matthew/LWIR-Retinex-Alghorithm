#include <iostream>
#include <vector>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <stdexcept>

#include <opencv2/opencv.hpp>

static constexpr int   FWIDTH    = 640;
static constexpr int   FHEIGHT   = 512;
static constexpr int   ADC_MAX   = 16383;
static constexpr float ADC_MAX_f = 16383.0;

class Retinex
{
    const std::vector<uint16_t> &f;

public:
    explicit Retinex(const std::vector<uint16_t> &f) : f(f) {}

    std::vector<float> gaussian_kernel(float sigma, int scale)
    {
        float radius = static_cast<float>(scale) * sigma;
        int klen     = 2 * static_cast<uint16_t>(radius) + 1;

        std::vector<float> k(klen);

        float kernel_sum = 0.0f;
        float s2         = 2.0f * (float)sigma * (float)sigma;

        for (int i = 0; i < klen; ++i)
        {
            float off = (float)(i - radius);
            k[i] = std::exp(-(off * off) / s2);
            kernel_sum += k[i];
        }
        for (int i = 0; i < klen; ++i) k[i] /= kernel_sum;
        return k;
    }

    std::vector<uint16_t> gaussian_blur(int sigma)
    {
        bool  large     = (sigma > 30) ? 1 : 0;
        int   scale     = (large) ? 8 : 1;
        float sigma_eff = (large) ? (float)sigma / scale : (float)sigma;

        std::vector<float> k = gaussian_kernel(sigma_eff, scale);
        int klen             = (int)k.size();
        int radius           = klen / 2;

        int fcol = FHEIGHT;
        int frow = FWIDTH;

        std::unique_ptr<float[]> first(new float[(size_t)FWIDTH * FHEIGHT]);
        std::vector<uint32_t>    boxes          ((size_t)(FWIDTH/scale) * (FHEIGHT/scale));
        std::vector<uint16_t>    tmp            (FWIDTH * fcol);
        std::vector<uint16_t>    unscaled_out   (FWIDTH * FHEIGHT);
        std::vector<uint16_t>    scaled_out     (FWIDTH * FHEIGHT);

        //######################################
        //  Scaling
        //######################################
        if (large)
        {
            fcol = FHEIGHT/scale;
            frow = FWIDTH/scale;

            for (int y_f = 0; y_f < FHEIGHT; y_f++)
            {
                const uint16_t *row = f.data() + y_f*FWIDTH;

                for (int batch = 0; batch < frow; batch++)
                {
                    for (int i = 0; i < scale; i++)
                    {
                        boxes[(y_f / scale) * frow + batch] += row[batch*scale + i];
                    }
                    // average box for new pix
                    if ((y_f+1)%scale == 0)
                    {
                        boxes[(y_f / scale) * frow + batch] /= scale*scale;
                    }
                }
            }
        }
        //######################################
        //  Gaussian kernel processing
        //######################################
        //      First stage (through rows)
        //######################################
        if (large)
        {
            const uint32_t* row;

            for (int y_f = 0; y_f < fcol; ++y_f)
            {
                row = boxes.data() + y_f*frow;

                for (int x_f = 0; x_f < frow; ++x_f)
                {
                    float prekernel = 0.0f;
                    for (int i_k = 0; i_k < klen; ++i_k)
                    {
                        int idx = x_f + i_k - radius;

                        if (idx < 0)          idx = 0;
                        else if (idx >= frow) idx = frow - 1;

                        prekernel += k[i_k] * (float)row[idx];
                    }
                    first[y_f * frow + x_f] = prekernel + 0.5f;
                }
            }
        }
        else
        {
            const uint16_t* row;

            for (int y_f = 0; y_f < fcol; ++y_f)
            {
                row = f.data() + y_f*frow;

                for (int x_f = 0; x_f < frow; ++x_f)
                {
                    float prekernel = 0.0f;
                    for (int i_k = 0; i_k < klen; ++i_k)
                    {
                        int idx = x_f + i_k - radius;

                        if (idx < 0)          idx = 0;
                        else if (idx >= frow) idx = frow - 1;

                        prekernel += k[i_k] * (float)row[idx];
                    }
                    first[y_f * frow + x_f] = prekernel + 0.5f;
                }
            }
        }
        //######################################
        //      Second stage (through columns)
        //######################################
        for (int y_f = 0; y_f < fcol; ++y_f)
        {
            for (int x_f = 0; x_f < frow; ++x_f)
            {
                float prekernel = 0.0f;
                for (int i_k = 0; i_k < klen; ++i_k)
                {
                    int idx = y_f + i_k - radius;
                    if (idx < 0)          idx = 0;
                    else if (idx >= fcol) idx = fcol - 1;

                    prekernel += k[i_k] * first[idx * frow + x_f];
                }
                if (prekernel < 0.0f)      prekernel = 0.0f;
                if (prekernel > ADC_MAX_f) prekernel = ADC_MAX_f;
                unscaled_out[y_f * frow + x_f] = (uint16_t)(prekernel + 0.5f);
            }
        }
        //######################################
        //  Reverse scaling
        //######################################
        if (large)
        {
            float x0 = 0;
            float x1 = 0;
            float dx = 0;

            float y0 = 0;
            float y1 = 0;
            float dy = 0;

            for (int y = 0; y < fcol; ++y)
            {
                for (int x = 0; x < frow; ++x)
                {
                    int x0 = unscaled_out[y*frow + x];
                    int x1 = (x + 1 < frow) ? unscaled_out[y*frow + x + 1] : x0;

                    for (int i = 0; i < scale; ++i)
                        tmp[y*FWIDTH + x*scale + i] = (uint16_t)(x0 + (x1 - x0) * i / scale);
                }
            }

            for (int y = 0; y < fcol; ++y)
            {
                for (int x = 0; x < FWIDTH; ++x)
                {
                    int y0 = tmp[y*FWIDTH + x];
                    int y1 = (y + 1 < fcol) ? tmp[(y+1)*FWIDTH + x] : y0;

                    for (int i = 0; i < scale; ++i)
                        scaled_out[(y*scale + i)*FWIDTH + x] = (uint16_t)(y0 + (y1 - y0) * i / scale);
                }
            }

            return scaled_out;
        }
        return unscaled_out;
    }

    std::vector<uint16_t> enhance(int sigma_s, int sigma_m, int sigma_l)
    {
        std::vector<uint16_t> blured_s (FWIDTH * FHEIGHT);
        std::vector<uint16_t> blured_m (FWIDTH * FHEIGHT);
        std::vector<uint16_t> blured_l (FWIDTH * FHEIGHT);
        std::vector<uint16_t> res      (FWIDTH * FHEIGHT);
        std::vector<int>      R        (FWIDTH * FHEIGHT);

        blured_s = gaussian_blur(sigma_s);
        blured_m = gaussian_blur(sigma_m);
        blured_l = gaussian_blur(sigma_l);

        std::cout << "blured s " << blured_s[100*FWIDTH + 100] << std::endl;;
        std::cout << "blured m " << blured_m[100*FWIDTH + 100] << std::endl;;
        std::cout << "blured l " << blured_l[100*FWIDTH + 100] << std::endl;;

        int rmin = 0;
        int rmax = 0;

        const uint16_t* row;

        for (int y = 0; y < FHEIGHT; y++)
        {
            row = f.data() + y*FWIDTH;

            for (int x = 0; x < FWIDTH; x++)
            {
                int idx = y * FWIDTH + x;
                int pix = (int)row[x] - (((int)blured_s[idx] + (int)blured_m[idx] + (int)blured_l[idx]) / 3);

                if (x==0 && y==0)
                {
                    rmin = pix;
                    rmax = pix;
                }

                R[idx] = pix;
                if (pix < rmin) rmin = pix;
                if (pix > rmax) rmax = pix;
            }
        }

        rmin += 600;
        rmax -= 600;

        int range = rmax - rmin;

        std::cout << "rmin = " << rmin << " rmax = " << rmax << " range = " << range << std::endl;

        for (int i = 0; i < FWIDTH * FHEIGHT; ++i)
        {
            int v = ((R[i] - rmin)* ADC_MAX) / range;
            if (v < 0)     v = 0;
            if (v > ADC_MAX) v = ADC_MAX;
            res[i] = (uint16_t)v;
        }


        return res;
    }
};


std::vector<uint16_t> loadU16Binary(const std::string& filepath)
{
    std::ifstream in(filepath, std::ios::binary | std::ios::ate);
    if (!in)
        throw std::runtime_error("Cannot open file: " + filepath);

    const std::streamsize bytes = in.tellg();
    if (bytes < 0)
        throw std::runtime_error("Cannot get file size: " + filepath);

    if (bytes % static_cast<std::streamsize>(sizeof(uint16_t)) != 0)
        throw std::runtime_error("File size is not multiple of uint16_t: " + filepath);

    std::vector<uint16_t> data(
        static_cast<size_t>(bytes / static_cast<std::streamsize>(sizeof(uint16_t)))
    );

    in.seekg(0, std::ios::beg);
    if (!in.read(reinterpret_cast<char*>(data.data()), bytes))
        throw std::runtime_error("Read failed: " + filepath);

#if defined(__BYTE_ORDER__) && (__BYTE_ORDER__ == __ORDER_BIG_ENDIAN__)
    for (auto& v : data)
        v = static_cast<uint16_t>((v >> 8) | (v << 8));
#endif

    return data;
}

void saveU16Binary(const std::string& filepath,
                   const std::vector<uint16_t>& data)
{
    std::ofstream out(filepath, std::ios::binary | std::ios::trunc);
    if (!out)
        throw std::runtime_error("Cannot open file for writing: " + filepath);

#if defined(__BYTE_ORDER__) && (__BYTE_ORDER__ == __ORDER_BIG_ENDIAN__)
    std::vector<uint16_t> tmp(data.size());
    for (size_t i = 0; i < data.size(); ++i)
    {
        uint16_t v = data[i];
        tmp[i] = static_cast<uint16_t>((v >> 8) | (v << 8));
    }
    out.write(reinterpret_cast<const char*>(tmp.data()),
              static_cast<std::streamsize>(tmp.size() * sizeof(uint16_t)));
#else
    out.write(reinterpret_cast<const char*>(data.data()),
              static_cast<std::streamsize>(data.size() * sizeof(uint16_t)));
#endif

    if (!out)
        throw std::runtime_error("Write failed: " + filepath);
}

int main()
{
    const std::string filePathLoad = "D:/Work2/py/img/retinex/frame.bin";
    const std::string filePathLoad = "/opt/hdd/img/py/retinex/rtx/frame.bin";
    const std::string filePathSave = "D:/Work2/py/img/retinex/out.bin";
    const std::string filePathSave = "/opt/hdd/img/py/retinex/rtx/out.bin";
    std::vector<uint16_t> frame = loadU16Binary(filePathLoad);

    if (frame.size() != static_cast<size_t>(FWIDTH) * FHEIGHT)
    {
        std::cerr << "Bad frame size: " << frame.size()
                  << ", expected " << FWIDTH * FHEIGHT << "\n";
        return -1;
    }

    std::cout << "Frame (100, 100) " << frame[100*FHEIGHT + 100] << std::endl;

    Retinex rtx(frame);

    auto start = std::chrono::steady_clock::now();

    std::vector<uint16_t> res = rtx.enhance(4, 50, 200);
    //std::vector<uint16_t> res = rtx.gaussian_blur(200);

    auto end          = std::chrono::steady_clock::now();
    auto duration     = end - start;
    auto microseconds = std::chrono::duration_cast<std::chrono::microseconds>(duration).count();

    std::cout << "Time : " << microseconds << " us" << std::endl;

    if (res.size() != static_cast<size_t>(FWIDTH) * FHEIGHT)
    {
        std::cerr << "Unexpected result size\n";
        return -1;
    }

    saveU16Binary(filePathSave, res);

    cv::Mat mat(FHEIGHT, FWIDTH, CV_16UC1, res.data());
    if (!cv::imwrite("frame.png", mat)) std::cout << "Saving failed!" << std::endl;

    return 0;
}
